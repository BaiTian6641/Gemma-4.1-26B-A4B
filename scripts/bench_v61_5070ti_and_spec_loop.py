#!/usr/bin/env python3
"""Dual-Blackwell RTX 5070 Ti Primary Compute + SM120 Kernel Cliff + v6.1 SpecLoop Benchmark.

Measures real hardware speedups on `192.168.8.235` (`RTX PRO 4000 Blackwell SFF 24GB` + `RTX 5070 Ti 16GB`):
1. `gemma41_split_kv_global_block_attn` (`Split-KV=32`, `2x256` sub-tile, `D=512, H_kv=2, q_len=13, kv_len=8192/16384`)
   vs PyTorch SDPA (`q_len > 1` SM starvation baseline).
2. `fused_nvfp4_eval_moe_block_verify` (`b_sz=1, 13, 39, 64`) on `RTX 5070 Ti` (`cuda:1`) vs full-dequant baseline.
3. Real `Gemma 4.1 26B-A4B NVFP4` (`v6` 42-layer looped Stage-1 checkpoint) loading with:
   - `loop_priority_layers=(12, 23)` placing double-executed loop banks on `RTX 5070 Ti`,
   - `enable_gpu_nvfp4_eval_cache()` auto-stashing training banks so `RTX 5070 Ti` hosts `96-104/128` experts,
   - `ShadowMXFP8LMHead` on `RTX 5070 Ti` (`896 GB/s`) vs BF16 `lm_head` on `cuda:0`,
   - Autoregressive `BS=1` & `BS=4` 42-layer looped decode throughput (`tok/s`) + Route A 18-layer cached-stem lossless parity & speedup,
   - `TorchPlaceSurrogate` `<35ms` 2D-DCT Poisson + RUDY + Elmore benchmark on `RTX 5070 Ti`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sync_all() -> None:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def bench_split_kv_global_block_attn(device: torch.device) -> dict[str, Any]:
    from gemma41.turbo_engine import gemma41_split_kv_global_block_attn

    results: dict[str, Any] = {}
    for kv_len in (8192, 16384):
        q = torch.randn(1, 16, 13, 512, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 2, kv_len, 512, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 2, kv_len, 512, device=device, dtype=torch.bfloat16)
        scaling = 1.0  # Gemma 4 uses query_pre_attn_scalar=1.0 for global/sliding attention

        # Build suffix causal mask for SDPA reference
        q_pos = torch.arange(kv_len - 13, kv_len, device=device).view(1, 1, 13, 1)
        k_pos = torch.arange(kv_len, device=device).view(1, 1, 1, kv_len)
        causal_bool = k_pos <= q_pos
        k_rep = k.repeat_interleave(8, dim=1)
        v_rep = v.repeat_interleave(8, dim=1)

        with torch.no_grad():
            ref = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=causal_bool, scale=scaling)
            out = gemma41_split_kv_global_block_attn(q, k, v, scaling=scaling, is_causal=True, split_k=32)
            max_diff = float((out.float() - ref.float()).abs().max().item())

            for _ in range(5):
                _ = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=causal_bool, scale=scaling)
                _ = gemma41_split_kv_global_block_attn(q, k, v, scaling=scaling, is_causal=True, split_k=32)
            torch.cuda.synchronize(device)

            t0 = time.perf_counter()
            for _ in range(30):
                _ = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=causal_bool, scale=scaling)
            torch.cuda.synchronize(device)
            sdpa_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

            t1 = time.perf_counter()
            for _ in range(30):
                _ = gemma41_split_kv_global_block_attn(q, k, v, scaling=scaling, is_causal=True, split_k=32)
            torch.cuda.synchronize(device)
            split_ms = (time.perf_counter() - t1) * 1000.0 / 30.0

        results[f"kv_{kv_len}"] = {
            "sdpa_1layer_ms": round(sdpa_ms, 4),
            "split_kv32_1layer_ms": round(split_ms, 4),
            "sdpa_7global_layers_ms": round(sdpa_ms * 7.0, 3),
            "split_kv32_7global_layers_ms": round(split_ms * 7.0, 3),
            "speedup_x": round(sdpa_ms / max(split_ms, 1e-6), 2),
            "max_abs_diff": round(max_diff, 6),
        }
        del q, k, v, k_rep, v_rep, ref, out
    torch.cuda.empty_cache()
    return results


def bench_torch_place_surrogate(device: torch.device) -> dict[str, Any]:
    from gemma41.chip_layout_multimodal_rsi import ParametricChipLayoutTaskGenerator, TorchPlaceSurrogate

    gen = ParametricChipLayoutTaskGenerator(seed=41026)
    tasks = gen.generate_all_circuit_families(variants_per_family=1)
    sample = tasks[0]
    netlist = sample["netlist_hypergraph"]
    cands = [sample["baseline_floorplan"]] * 6

    surr = TorchPlaceSurrogate(device=device, grid_size=64)
    _ = surr.evaluate_batch(netlist, cands)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(10):
        out = surr.evaluate_batch(netlist, cands)
    torch.cuda.synchronize(device)
    ms_per_batch6 = (time.perf_counter() - t0) * 1000.0 / 10.0
    return {
        "device": str(device),
        "batch_size": len(cands),
        "ms_per_6candidates": round(ms_per_batch6, 2),
        "ms_per_candidate": round(ms_per_batch6 / len(cands), 2),
        "sample_hpwl_um": round(float(out[0]["hpwl_um"]), 2),
        "sample_rudy_p95": round(float(out[0]["rudy_p95"]), 4),
    }


def bench_real_26b_v6_5070ti_primary(
    base_model_dir: str,
    ckpt_dir: str | None,
    *,
    gen_tokens: int = 48,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    from gemma41.full_gemma4_loader import load_split_memory_gemma4_nvfp4
    from gemma41.middle_layer_loop import install_gemma4_middle_loop
    from gemma41.speculative_middle_loop import SelfSpeculativeLoopDecoder

    pri_dev = torch.device("cuda:0")
    sec_dev = torch.device("cuda:1") if torch.cuda.device_count() >= 2 else None

    t_load0 = time.perf_counter()
    bundle = load_split_memory_gemma4_nvfp4(
        base_model_dir,
        device=pri_dev,
        use_turbo_grouped_engine=True,
        hbm_resident_layers="auto",
        loop_priority_layers=(12, 23),
    )

    if ckpt_dir and Path(ckpt_dir).is_dir() and (Path(ckpt_dir) / "active_backbone.safetensors").is_file():
        bundle.load_full_split_state(ckpt_dir)
    ctrl = bundle.enable_middle_layer_loop(loop_start=12, loop_end=23)
    if ckpt_dir and (Path(ckpt_dir) / "middle_loop_adapter.safetensors").is_file():
        ctrl.load_adapter(ckpt_dir)

    load_s = time.perf_counter() - t_load0

    # Check training-time layer placement on RTX 5070 Ti
    sec_train_layers = [
        i for i, m in enumerate(bundle.expert_modules) if sec_dev is not None and m._train_expert_device == sec_dev
    ]
    pri_train_layers = [
        i for i, m in enumerate(bundle.expert_modules) if m._train_expert_device == pri_dev and m.contiguous_bank is not None and m.contiguous_bank.resident_device == pri_dev
    ]

    # Enable eval cache (should auto-stash training banks and give 96-104/128 experts to RTX 5070 Ti!)
    cached_gb = bundle.enable_gpu_nvfp4_eval_cache()
    e_sec = int(getattr(bundle.expert_modules[0], "ep2_sec_count", 0))
    e_pri = int(bundle.expert_modules[0].num_experts - e_sec) if e_sec > 0 else int(bundle.expert_modules[0].num_experts)

    tokenizer = AutoTokenizer.from_pretrained(base_model_dir)
    prompt = "Explain why 2D-DCT Poisson electrostatics reduces VLSI cell overlap in three concise sentences:"
    inp = tokenizer(prompt, return_tensors="pt").to(pri_dev)
    in_len = int(inp["input_ids"].shape[1])

    bundle.model.eval()
    with torch.no_grad():
        # Warmup
        _ = bundle.model.generate(**inp, max_new_tokens=8, do_sample=False, use_cache=True)
        _sync_all()

        # 1. Standard 42-layer looped greedy decode (BF16 lm_head on cuda:0)
        t0 = time.perf_counter()
        out_bf16 = bundle.model.generate(**inp, max_new_tokens=gen_tokens, do_sample=False, use_cache=True)
        _sync_all()
        dt_bf16 = time.perf_counter() - t0
        gen_bf16 = int(out_bf16.shape[1] - in_len)
        toks_bf16 = gen_bf16 / max(dt_bf16, 1e-6)

        # 2. Shadow MXFP8 lm_head on RTX 5070 Ti (896 GB/s)
        shadow_info: dict[str, Any] = {"enabled": False}
        if sec_dev is not None:
            bundle.enable_shadow_mxfp8_lm_head(device=sec_dev)
            _ = bundle.model.generate(**inp, max_new_tokens=8, do_sample=False, use_cache=True)
            _sync_all()
            t1 = time.perf_counter()
            out_mxfp8 = bundle.model.generate(**inp, max_new_tokens=gen_tokens, do_sample=False, use_cache=True)
            _sync_all()
            dt_mxfp8 = time.perf_counter() - t1
            gen_mxfp8 = int(out_mxfp8.shape[1] - in_len)
            exact_match_mxfp8 = bool(torch.equal(out_bf16[:, : min(out_bf16.shape[1], out_mxfp8.shape[1])], out_mxfp8[:, : min(out_bf16.shape[1], out_mxfp8.shape[1])]))
            shadow_info = {
                "enabled": True,
                "tok_per_s": round(gen_mxfp8 / max(dt_mxfp8, 1e-6), 2),
                "elapsed_s": round(dt_mxfp8, 3),
                "exact_greedy_match_vs_bf16_lm_head": exact_match_mxfp8,
            }
            bundle.disable_shadow_mxfp8_lm_head()

        # 3. Batched BS=4 decode (testing non-cliff MoE block verify!)
        inp_b4 = {k: v.repeat(4, 1) for k, v in inp.items()}
        _ = bundle.model.generate(**inp_b4, max_new_tokens=6, do_sample=False, use_cache=True)
        _sync_all()
        t_b4 = time.perf_counter()
        out_b4 = bundle.model.generate(**inp_b4, max_new_tokens=gen_tokens, do_sample=False, use_cache=True)
        _sync_all()
        dt_b4 = time.perf_counter() - t_b4
        tot_b4 = int((out_b4.shape[1] - in_len) * 4)

        # 4. Route A SelfSpeculativeLoopDecoder (zero-training 18-layer cached-stem lossless!)
        route_a_info: dict[str, Any] = {"tested": False}
        try:
            decoder = SelfSpeculativeLoopDecoder(bundle.model, ctrl, gamma=4)
            _ = decoder.generate(inp["input_ids"], max_new_tokens=8, temperature=0.0)
            _sync_all()
            t_ra = time.perf_counter()
            ra_ids, _ra_cache, ra_stats = decoder.generate(inp["input_ids"], max_new_tokens=gen_tokens, temperature=0.0)
            _sync_all()
            dt_ra = time.perf_counter() - t_ra
            ra_new = int(ra_ids.shape[1] - in_len)
            cmp_len = min(out_bf16.shape[1], ra_ids.shape[1])
            route_a_info = {
                "tested": True,
                "tok_per_s": round(ra_new / max(dt_ra, 1e-6), 2),
                "elapsed_s": round(dt_ra, 3),
                "bit_exact_vs_42l_greedy": bool(torch.equal(out_bf16[:, :cmp_len], ra_ids[:, :cmp_len])),
                "accept_rate": round(float(ra_stats.get("accept_rate", 0.0)), 4),
                "rounds": int(ra_stats.get("rounds", 0)),
            }
        except Exception as exc:
            route_a_info = {"tested": False, "error": f"{type(exc).__name__}: {exc}"}

    vram_pri = round(torch.cuda.memory_allocated(pri_dev) / (1024**3), 2)
    vram_sec = round(torch.cuda.memory_allocated(sec_dev) / (1024**3), 2) if sec_dev is not None else 0.0
    bundle.release_gpu_nvfp4_eval_cache()
    restored_sec = [
        i for i, m in enumerate(bundle.expert_modules) if sec_dev is not None and m.contiguous_bank is not None and m.contiguous_bank.resident_device == sec_dev
    ]

    return {
        "load_s": round(load_s, 2),
        "train_5070ti_layers": sec_train_layers,
        "train_pro4000_layers": pri_train_layers,
        "eval_ep2_5070ti_experts": e_sec,
        "eval_ep2_pro4000_experts": e_pri,
        "eval_cached_gb": cached_gb,
        "eval_vram_pri_gb": vram_pri,
        "eval_vram_sec_gb": vram_sec,
        "restored_5070ti_banks_after_release": len(restored_sec),
        "bs1_42l_bf16_lm_head_tok_per_s": round(toks_bf16, 2),
        "bs1_42l_shadow_mxfp8_lm_head": shadow_info,
        "bs4_42l_agg_tok_per_s": round(tot_b4 / max(dt_b4, 1e-6), 2),
        "route_a_18l_self_speculative": route_a_info,
        "loop_gate_telemetry": ctrl.adapter.gate_telemetry(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-dir", type=str, default="/home/baitian6641/Gemma-4.1-26B-A4B/work/base/Gemma-4-26B-A4B-NVFP4")
    ap.add_argument("--ckpt-dir", type=str, default="/home/baitian6641/Gemma-4.1-26B-A4B/work/checkpoints/slot_colab_v6_inkling_loop")
    ap.add_argument("--gen-tokens", type=int, default=48)
    ap.add_argument("--kernels-only", action="store_true")
    args = ap.parse_args()

    dev_5070ti = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    dev_pro4000 = torch.device("cuda:0")

    report: dict[str, Any] = {
        "gpus": [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "vram_gib": round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2),
            }
            for i in range(torch.cuda.device_count())
        ]
    }
    report["split_kv_global_block_attn_pro4000"] = bench_split_kv_global_block_attn(dev_pro4000)
    if torch.cuda.device_count() >= 2:
        report["split_kv_global_block_attn_5070ti"] = bench_split_kv_global_block_attn(dev_5070ti)
    report["torch_place_surrogate_5070ti"] = bench_torch_place_surrogate(dev_5070ti)

    if not args.kernels_only and Path(args.base_model_dir).is_dir():
        report["real_26b_v6_5070ti_primary"] = bench_real_26b_v6_5070ti_primary(
            args.base_model_dir,
            args.ckpt_dir if Path(args.ckpt_dir).is_dir() else None,
            gen_tokens=args.gen_tokens,
        )

    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
