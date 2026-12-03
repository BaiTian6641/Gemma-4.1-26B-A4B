#!/usr/bin/env python3
"""Real 26B Dual-Blackwell (`RTX PRO 4000 24GB` + `RTX 5070 Ti 16GB`) Benchmark for Trained v6.1 Sidecars.

Evaluates the 1,000-step frozen-backbone distilled `v6.1` sidecars (`byte_diff == 0`) on real
42-layer `Gemma 4.1 26B-A4B NVFP4` (`slot_colab_v6_inkling_loop`):
  1. Baseline 42-layer greedy decode (`ShadowMXFP8LMHead` on `RTX 5070 Ti` `896 GB/s`)
  2. Layer 1 Route A (`SelfSpeculativeLoopDecoder` 18L verify, with & without trained `LatentDeltaSpeculator`)
  3. Layer 2 (`TriCacheDFlashCoordinator` + trained `DFlashDSparkLoopModel` in BF16 on `RTX 5070 Ti`):
     - Sweeps `(block_size, surv_threshold)` across VLSI prose, Python code, and SystemVerilog RTL prompts
     - Reports `draft_ms`, `verify_ms`, `mean_accepted_drafts`, `mean_emitted`, `tok/s`, `speedup_x`,
       and strict `bit_exact_vs_42l_greedy == True`
  4. Layer 1 Route B Prefill `MoRD` (`AdaptiveMiddleLoopSkipper` with trained `g_phi` + `B-KV1` at 80% skip):
     - Measures `2048`-token & `4096`-token prefill wall time, `prefill_speedup_x`, zero KV holes,
       and next-token distribution parity (`top1_match`, `kl_div`).
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SRC_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


PROMPTS: dict[str, str] = {
    "vlsi_prose": (
        "Explain step by step how 2D-DCT Poisson electrostatics and RUDY wire-congestion maps "
        "jointly guide macro placement in modern sub-5nm VLSI physical design, including how "
        "Rent's rule predicts routing demand:"
    ),
    "python_code": (
        "Write a clean, self-contained Python 3.11 module implementing a thread-safe LRU cache "
        "with TTL expiration using a doubly-linked list and dictionary, including type hints "
        "and a short usage example:\n\n```python\n"
    ),
    "sv_rtl": (
        "Write a synthesizable SystemVerilog synchronous parameterized FIFO module (`sync_fifo`) "
        "with `DATA_W=32`, `DEPTH=16`, `full`, `empty`, `almost_full`, and registered read output:\n\n"
        "```systemverilog\n"
    ),
}


def _sync_all() -> None:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def _load_kv_forwarder(text_cfg: Any, sidecar_dir: Path, device: torch.device) -> Any:
    from safetensors.torch import load_file as st_load
    from gemma41.speculative_middle_loop import Pass1ToPass2KVForwarder

    cfg_path = sidecar_dir / "b_kv1_kv_forwarder.config.json"
    sf_path = sidecar_dir / "b_kv1_kv_forwarder.safetensors"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    fwd = Pass1ToPass2KVForwarder(
        text_cfg,
        loop_start=int(cfg.get("loop_start", 12)),
        loop_end=int(cfg.get("loop_end", 23)),
        mode=str(cfg.get("mode", "conformal_2x2")),
        rope_layout=str(cfg.get("rope_layout", "rotate_half")),
    )
    sd = st_load(str(sf_path), device="cpu")
    fwd.load_state_dict(sd, strict=True)
    return fwd.to(device=device)


def _run_timed_dflash_generate(
    coord: Any,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    block_size: int,
    surv_threshold: float,
    eos_token_id: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run `TriCacheDFlashCoordinator` with fine-grained prefill / draft / verify timing."""
    from gemma41.dflash_loop_drafter import DSparkMarkovConfidenceHead, leviathan_block_rejection_sample
    from gemma41.speculative_middle_loop import DualLoopCacheManager

    _sync_all()
    t_pref0 = time.perf_counter()
    prefill_logits, main_cache, dflash_cache = coord.prefill(input_ids)
    _sync_all()
    prefill_ms = (time.perf_counter() - t_pref0) * 1000.0

    first_tok = prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [first_tok]
    emitted_total = 1
    anchor = first_tok

    rounds = 0
    total_drafted = 0
    total_accepted = 0
    total_draft_ms = 0.0
    total_verify_ms = 0.0
    total_sync_ms = 0.0

    l_start = int(coord.ctrl.loop_start)
    l_end = int(coord.ctrl.loop_end)
    n_total = int(coord.lm.config.num_hidden_layers)
    sw = int(getattr(coord.lm.config, "sliding_window", 1024) or 1024)
    p2_cache = getattr(main_cache, "_gemma41_pass2_cache")

    _sync_all()
    t_dec0 = time.perf_counter()

    while emitted_total < int(max_new_tokens):
        rem = int(max_new_tokens) - emitted_total
        step_blk = min(int(block_size), max(2, rem + 1))
        base_T = int(dflash_cache.get_seq_length(0))

        # 1. Draft on RTX 5070 Ti
        _sync_all()
        td0 = time.perf_counter()
        draft_ids, draft_probs_hot, surv_probs = coord.drafter.draft_block_parallel(
            anchor,
            embed_tokens=coord.lm.embed_tokens,
            dflash_cache=dflash_cache,
            start_pos=base_T,
            block_size=step_blk,
            temperature=0.0,
        )
        if surv_threshold > 0.0:
            b_eff = DSparkMarkovConfidenceHead.compute_effective_block_len(surv_probs, surv_threshold)
        else:
            b_eff = int(draft_ids.shape[1])
        cand_ids = torch.cat([anchor, draft_ids[:, :b_eff]], dim=1)
        _sync_all()
        total_draft_ms += (time.perf_counter() - td0) * 1000.0

        # 2. 42L Verify
        snap_main = DualLoopCacheManager.snapshot_sliding_eviction(
            main_cache, range(n_total), base_T, 1 + b_eff, sw=sw
        )
        snap_p2 = DualLoopCacheManager.snapshot_sliding_eviction(
            p2_cache, range(l_start, l_end + 1), base_T, 1 + b_eff, sw=sw
        )
        _sync_all()
        tv0 = time.perf_counter()
        target_logits, f_loop_ctx = coord.forward_42l_with_5taps(cand_ids, main_cache=main_cache)
        _sync_all()
        total_verify_ms += (time.perf_counter() - tv0) * 1000.0

        # 3. Lossless greedy rejection + Tri-Cache commit
        ts0 = time.perf_counter()
        k_acc, next_anchor = leviathan_block_rejection_sample(
            draft_ids[:, :b_eff],
            draft_probs_hot[:, :b_eff],
            target_logits,
            coord.drafter.frspec_head.hot_vocab_ids,
            temperature=0.0,
        )
        new_T = base_T + k_acc + 1
        if k_acc < b_eff:
            DualLoopCacheManager.crop_layer_range(
                main_cache, range(n_total), new_T, base_T + 1 + b_eff, snap_main
            )
            DualLoopCacheManager.crop_layer_range(
                p2_cache, range(l_start, l_end + 1), new_T, base_T + 1 + b_eff, snap_p2
            )
        coord.drafter.commit_verified_target_features(
            f_loop_ctx[:, : k_acc + 1, :], start_pos=base_T, dflash_cache=dflash_cache
        )
        _sync_all()
        total_sync_ms += (time.perf_counter() - ts0) * 1000.0

        accepted_seq = torch.cat([cand_ids[:, 1 : k_acc + 1], next_anchor], dim=1)
        anchor = next_anchor
        rounds += 1
        total_drafted += b_eff
        total_accepted += k_acc

        if accepted_seq.shape[1] > rem:
            accepted_seq = accepted_seq[:, :rem]
        generated.append(accepted_seq)
        emitted_total += int(accepted_seq.shape[1])

        if eos_token_id is not None and bool((accepted_seq == int(eos_token_id)).any().item()):
            break

    _sync_all()
    decode_s = time.perf_counter() - t_dec0
    full_gen = torch.cat(generated, dim=1)[:, : int(max_new_tokens)]
    if eos_token_id is not None and bool((full_gen == int(eos_token_id)).any().item()):
        eos_pos = int(torch.nonzero(full_gen[0] == int(eos_token_id), as_tuple=False)[0, 0].item())
        full_gen = full_gen[:, : eos_pos + 1]

    coord.assert_tri_cache_invariant(main_cache, dflash_cache)
    n_emitted = int(full_gen.shape[1])
    total_s = (prefill_ms / 1000.0) + decode_s
    return torch.cat([input_ids, full_gen], dim=1), {
        "block_size": int(block_size),
        "surv_threshold": float(surv_threshold),
        "rounds": rounds,
        "emitted": n_emitted,
        "mean_drafted_per_round": round(total_drafted / max(1, rounds), 2),
        "mean_accepted_drafts": round(total_accepted / max(1, rounds), 3),
        "mean_emitted_per_round": round((n_emitted - 1) / max(1, rounds), 3),
        "draft_accept_rate": round(total_accepted / max(1, total_drafted), 4),
        "prefill_ms": round(prefill_ms, 2),
        "draft_ms_per_round": round(total_draft_ms / max(1, rounds), 2),
        "verify_ms_per_round": round(total_verify_ms / max(1, rounds), 2),
        "sync_ms_per_round": round(total_sync_ms / max(1, rounds), 2),
        "decode_only_tok_per_s": round(max(1, n_emitted - 1) / max(decode_s, 1e-6), 2),
        "end_to_end_tok_per_s": round(n_emitted / max(total_s, 1e-6), 2),
        "tri_cache_invariant_ok": True,
    }


def _bench_prefill_mord(
    bundle: Any,
    ctrl: Any,
    speculator: Any,
    kv_forwarder: Any,
    tokenizer: Any,
    *,
    seq_lens: tuple[int, ...] = (1024, 2048, 4096),
    target_active_ratio: float = 0.20,
) -> dict[str, Any]:
    from transformers.cache_utils import DynamicCache
    from gemma41.speculative_middle_loop import AdaptiveMiddleLoopSkipper, DualLoopCacheManager

    pri_dev = next(bundle.model.parameters()).device
    lm = bundle.model.model.language_model
    base_text = (
        "In deep sub-5nm VLSI physical design, global placement minimizes wirelength subject to "
        "density equilibrium via 2D-DCT Poisson electrostatics while respecting RUDY routing "
        "congestion and Elmore timing slack budgets across hierarchical macro clusters. "
    )
    rep_ids = tokenizer.encode(base_text * 400, add_special_tokens=True)

    results: dict[str, Any] = {}
    chunk_size = 512
    for slen in seq_lens:
        ids = torch.tensor([rep_ids[:slen]], dtype=torch.long, device=pri_dev)

        def _run_prefill(cache_obj: Any) -> torch.Tensor:
            last_logits = None
            if slen <= chunk_size:
                out = bundle.model(input_ids=ids, past_key_values=cache_obj, use_cache=True)
                last_logits = out.logits[:, -1, :].float()
            else:
                for c0 in range(0, slen, chunk_size):
                    chunk = ids[:, c0 : min(slen, c0 + chunk_size)]
                    out = bundle.model(input_ids=chunk, past_key_values=cache_obj, use_cache=True)
                    last_logits = out.logits[:, -1, :].float()
            assert last_logits is not None
            return last_logits

        # 1. Full 42-layer prefill
        ctrl.spec_loop_hook = None
        cache_full = DynamicCache(config=lm.config)
        _sync_all()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits_full = _run_prefill(cache_full)
        _sync_all()
        ms_full = (time.perf_counter() - t0) * 1000.0
        top1_full = int(logits_full.argmax(dim=-1).item())
        p_full = torch.softmax(logits_full, dim=-1)
        del cache_full
        torch.cuda.empty_cache()

        # 2. MoRD 80%-skip prefill with trained `g_phi` + `B-KV1`
        skipper = AdaptiveMiddleLoopSkipper(
            speculator, kv_forwarder, target_active_ratio=float(target_active_ratio)
        )
        ctrl.spec_loop_hook = skipper
        cache_mord = DynamicCache(config=lm.config)
        _sync_all()
        t1 = time.perf_counter()
        with torch.no_grad():
            logits_mord = _run_prefill(cache_mord)
        _sync_all()
        ms_mord = (time.perf_counter() - t1) * 1000.0
        ctrl.spec_loop_hook = None

        sync_len = DualLoopCacheManager.assert_sync_invariant(cache_mord, ctrl.loop_start, ctrl.loop_end)
        top1_mord = int(logits_mord.argmax(dim=-1).item())
        log_q = torch.log_softmax(logits_mord, dim=-1)
        kl_div = float(F.kl_div(log_q, p_full, reduction="batchmean").item())
        cos_sim = float(F.cosine_similarity(logits_full, logits_mord, dim=-1).item())

        results[f"seq_{slen}"] = {
            "chunk_size": chunk_size,
            "full_42l_prefill_ms": round(ms_full, 2),
            "mord_prefill_ms": round(ms_mord, 2),
            "prefill_speedup_x": round(ms_full / max(ms_mord, 1e-6), 3),
            "full_prefill_tok_per_s": round(slen / max(ms_full / 1000.0, 1e-6), 1),
            "mord_prefill_tok_per_s": round(slen / max(ms_mord / 1000.0, 1e-6), 1),
            "skip_rate": round(skipper.skip_rate, 4),
            "zero_kv_holes_len": int(sync_len),
            "next_tok_top1_match": bool(top1_full == top1_mord),
            "next_tok_logit_cosine": round(cos_sim, 5),
            "next_tok_kl_div": round(kl_div, 5),
        }
        del cache_mord
        torch.cuda.empty_cache()

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-model-dir",
        type=str,
        default="/home/baitian6641/Gemma-4.1-26B-A4B/work/base/Gemma-4-26B-A4B-NVFP4",
    )
    ap.add_argument(
        "--ckpt-dir",
        type=str,
        default="/home/baitian6641/Gemma-4.1-26B-A4B/work/checkpoints/slot_colab_v6_inkling_loop",
    )
    ap.add_argument(
        "--sidecar-dir",
        type=str,
        default="/home/baitian6641/Gemma-4.1-26B-A4B/work/v61_dflash_specloop_sidecars",
    )
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--output-json", type=str, default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from gemma41.dflash_loop_drafter import DFlashDSparkLoopModel, TriCacheDFlashCoordinator
    from gemma41.full_gemma4_loader import load_split_memory_gemma4_nvfp4
    from gemma41.speculative_middle_loop import LatentDeltaSpeculator, SelfSpeculativeLoopDecoder

    pri_dev = torch.device("cuda:0")
    sec_dev = torch.device("cuda:1") if torch.cuda.device_count() >= 2 else pri_dev
    sidecar_dir = Path(args.sidecar_dir)

    t0 = time.perf_counter()
    bundle = load_split_memory_gemma4_nvfp4(
        args.base_model_dir,
        device=pri_dev,
        use_turbo_grouped_engine=True,
        hbm_resident_layers="auto",
        loop_priority_layers=(12, 23),
    )
    if args.ckpt_dir and Path(args.ckpt_dir).is_dir():
        bundle.load_full_split_state(args.ckpt_dir)
    ctrl = bundle.enable_middle_layer_loop(loop_start=12, loop_end=23)
    if args.ckpt_dir and (Path(args.ckpt_dir) / "middle_loop_adapter.safetensors").is_file():
        ctrl.load_adapter(args.ckpt_dir)

    lm = bundle.model.model.language_model

    # Load trained 1,000-step sidecars onto RTX 5070 Ti in BF16 BEFORE replacing lm_head with ShadowMXFP8LMHead
    drafter = DFlashDSparkLoopModel.load_safetensors(
        sidecar_dir / "dflash_dspark_loop.safetensors",
        share_lm_head_weight=bundle.model.lm_head.weight,
        device=sec_dev,
    ).to(device=sec_dev, dtype=torch.bfloat16)
    drafter.eval()

    speculator = LatentDeltaSpeculator.load_safetensors(
        sidecar_dir / "speculative_loop_head.safetensors",
        device=sec_dev,
    ).to(device=sec_dev, dtype=torch.bfloat16)
    speculator.eval()

    kv_forwarder = _load_kv_forwarder(lm.config, sidecar_dir, device=pri_dev)
    kv_forwarder.eval()

    # Reserve ~3.2 GiB on 5070 Ti so eval cache + ShadowMXFP8LMHead (726 MB) + DFlash BF16 (520 MB) fit cleanly
    cached_gb = bundle.enable_gpu_nvfp4_eval_cache(sec_reserve_gib=3.2)
    e_sec = int(getattr(bundle.expert_modules[0], "ep2_sec_count", 0))
    e_pri = int(bundle.expert_modules[0].num_experts - e_sec) if e_sec > 0 else int(bundle.expert_modules[0].num_experts)

    shadow_enabled = False
    if sec_dev != pri_dev:
        bundle.enable_shadow_mxfp8_lm_head(device=sec_dev)
        shadow_enabled = True

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_dir)
    bundle.model.eval()

    def _encode_chat(user_prompt: str) -> dict[str, torch.Tensor]:
        chat_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer(chat_str, return_tensors="pt", add_special_tokens=False).to(pri_dev)

    load_s = round(time.perf_counter() - t0, 2)
    vram_pri_gb = round(torch.cuda.memory_allocated(pri_dev) / (1024**3), 2)
    vram_sec_gb = round(torch.cuda.memory_allocated(sec_dev) / (1024**3), 2) if sec_dev != pri_dev else 0.0

    # Warmup
    warm_inp = _encode_chat(PROMPTS["vlsi_prose"])
    with torch.no_grad():
        _ = bundle.model.generate(**warm_inp, max_new_tokens=6, do_sample=False, use_cache=True)
    _sync_all()

    coord = TriCacheDFlashCoordinator(bundle.model, ctrl, drafter, block_size=16, surv_threshold=0.0)
    with torch.no_grad():
        _ = _run_timed_dflash_generate(coord, warm_inp["input_ids"], max_new_tokens=8, block_size=8, surv_threshold=0.0)
    _sync_all()

    prompt_results: dict[str, Any] = {}
    sweep_configs = [
        (8, 0.0),
        (12, 0.0),
        (16, 0.0),
        (16, 0.25),
        (16, 0.38),
    ]

    with torch.no_grad():
        for name, prompt_txt in PROMPTS.items():
            inp = _encode_chat(prompt_txt)
            in_len = int(inp["input_ids"].shape[1])

            # 1. Exact 42L baseline (greedy, fixed gen_tokens for apples-to-apples timing & bit-exact parity)
            _sync_all()
            tb0 = time.perf_counter()
            out_base = bundle.model.generate(
                **inp,
                max_new_tokens=args.gen_tokens,
                min_new_tokens=args.gen_tokens,
                do_sample=False,
                use_cache=True,
            )
            _sync_all()
            dt_base = time.perf_counter() - tb0
            gen_base = int(out_base.shape[1] - in_len)
            base_tok_s = gen_base / max(dt_base, 1e-6)

            # 2. Layer 1 Route A: SelfSpeculativeLoopDecoder (zero-training vs trained g_phi)
            route_a_zero = {}
            route_a_trained = {}
            for label, spec_obj in (("zero_train", None), ("trained_g_phi", speculator)):
                dec_ra = SelfSpeculativeLoopDecoder(
                    bundle.model, ctrl, speculator=spec_obj, gamma=6, risk_threshold=0.95
                )
                _sync_all()
                tra0 = time.perf_counter()
                ra_ids, _ra_c, ra_st = dec_ra.generate(
                    inp["input_ids"], max_new_tokens=args.gen_tokens, temperature=0.0, eos_token_id=None
                )
                _sync_all()
                dt_ra = time.perf_counter() - tra0
                ra_new = int(ra_ids.shape[1] - in_len)
                cmp_len = min(out_base.shape[1], ra_ids.shape[1])
                rec = {
                    "tok_per_s": round(ra_new / max(dt_ra, 1e-6), 2),
                    "speedup_vs_42l_x": round((ra_new / max(dt_ra, 1e-6)) / max(base_tok_s, 1e-6), 3),
                    "accept_rate": round(float(ra_st.get("accept_rate", 0.0)), 4),
                    "rounds": int(ra_st.get("rounds", 0)),
                    "bit_exact_vs_42l_greedy": bool(torch.equal(out_base[:, :cmp_len], ra_ids[:, :cmp_len])),
                }
                if label == "zero_train":
                    route_a_zero = rec
                else:
                    route_a_trained = rec

            # 3. Layer 2: Trained DFlash-DSpark-Loop sweep
            dflash_sweep: list[dict[str, Any]] = []
            for blk, thr in sweep_configs:
                df_ids, df_st = _run_timed_dflash_generate(
                    coord,
                    inp["input_ids"],
                    max_new_tokens=args.gen_tokens,
                    block_size=blk,
                    surv_threshold=thr,
                    eos_token_id=None,
                )
                cmp_len = min(out_base.shape[1], df_ids.shape[1])
                df_st["bit_exact_vs_42l_greedy"] = bool(torch.equal(out_base[:, :cmp_len], df_ids[:, :cmp_len]))
                df_st["first_mismatch_pos"] = (
                    -1
                    if df_st["bit_exact_vs_42l_greedy"]
                    else int(torch.nonzero(out_base[0, :cmp_len] != df_ids[0, :cmp_len], as_tuple=False)[0, 0].item()) - in_len
                )
                df_st["speedup_vs_42l_e2e_x"] = round(df_st["end_to_end_tok_per_s"] / max(base_tok_s, 1e-6), 3)
                df_st["speedup_vs_42l_decode_x"] = round(df_st["decode_only_tok_per_s"] / max(base_tok_s, 1e-6), 3)
                dflash_sweep.append(df_st)

            prompt_results[name] = {
                "prompt_tokens": in_len,
                "sample_output_preview": tokenizer.decode(out_base[0, in_len : in_len + 32].tolist()),
                "baseline_42l": {
                    "emitted": gen_base,
                    "elapsed_s": round(dt_base, 3),
                    "tok_per_s": round(base_tok_s, 2),
                },
                "route_a_zero_train": route_a_zero,
                "route_a_trained_g_phi": route_a_trained,
                "dflash_dspark_sweep": dflash_sweep,
            }
            gc.collect()
            torch.cuda.empty_cache()

    # 4. Layer 1 Route B Prefill MoRD (80% Pass-2 skip with trained g_phi + B-KV1)
    prefill_mord = _bench_prefill_mord(
        bundle, ctrl, speculator, kv_forwarder, tokenizer, seq_lens=(1024, 2048, 4096), target_active_ratio=0.20
    )

    report = {
        "hardware": {
            "gpu_0": torch.cuda.get_device_name(0),
            "gpu_1": torch.cuda.get_device_name(1) if torch.cuda.device_count() >= 2 else None,
            "load_s": load_s,
            "eval_cached_gb": cached_gb,
            "eval_ep2_5070ti_experts": e_sec,
            "eval_ep2_pro4000_experts": e_pri,
            "shadow_mxfp8_lm_head_on_5070ti": shadow_enabled,
            "vram_pri_gb": vram_pri_gb,
            "vram_sec_gb": vram_sec_gb,
        },
        "prompts": prompt_results,
        "prefill_mord_80pct_skip": prefill_mord,
    }
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
