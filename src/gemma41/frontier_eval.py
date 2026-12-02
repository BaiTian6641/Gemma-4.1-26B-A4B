"""Zero-Contamination 8-Track Held-Out Frontier & Aesthetic Benchmark Scorecard
+ DDR5 System RAM KV-Cache Offloading + Two-Phase `s1` `<think>` Budget Forcing
+ Seeded Stratified Random Benchmark Sampling + 5-Axis `ConversationalFeelTracker`.

Evaluates any loaded `LoadedSplitGemma4Bundle` (standalone and/or with the evolved GUARD harness)
across strictly held-out, deterministically random-sampled (`sample_seed=41026`) evaluation slices:
1. Terminal-Bench 4.1 (`harborframework/terminal-bench@v4.1.0` CLI command/script accuracy)
2. HLE-Verified & HLE-Rolling (`lmms-lab/HLE-Verified` Gold + `cais/hle-rolling`)
3. SWE-bench Verified (`princeton-nlp/SWE-bench_Verified` repo-stratified random issues + patch validity)
4. MLIRBench (`mlirbench/MLIRBench` dialect/label-stratified `EQUIV` / `DIVERGE` / `ERROR` IR semantics)
5. SWE-Bench Pro (`ScaleAI/SWE-bench_Pro` repo-stratified multi-language enterprise issues)
6. DeepSWE (`datacurve/deep-swe` 10-repo live executable `git apply` + Python/Rust test suite)
7. HDL Suite (`nvidia/cvdp-benchmark-dataset` & `VerilogEval v2` 12-module live Verilator+Yosys pass rate)
8. Aesthetic Suite (`tencent/ArtifactsBenchmark`, `OmniSVG/MMSVGBench`, `bolangxian/AesBench`
   8-task live Playwright/`resvg` + Intel Arc Pro B50 `xpu:0` perceptual aesthetic scorecard)
+ 10-Probe 2025-2026 World Knowledge Audit + 8-Turn 5-Axis Neon `ConversationalFeelTracker`.
"""
from __future__ import annotations

import gc
import inspect
import math
import random
import re
from typing import Any, Callable, Sequence
import zlib

import torch
from PIL import Image

from pathlib import Path

from .benchmark_sandboxes import (
    build_aesthetic_eval_pool,
    build_deepswe_expanded_pool,
    build_hdl_eval_suite_pool,
    build_multimodal_and_text_hfe_families,
    build_offline_hle_exact_pool,
    build_offline_mlir_exact_pool,
    build_swebench_pro_exec_pool,
    build_swebench_verified_exec_pool,
    build_terminal_bench_container_pool,
    detect_local_podman_shell_image,
    execute_swe_repo_patch_task,
    execute_terminal_bench_container_task,
    score_hfe_single_rollout,
    validate_gate3_scorecard_contract,
)
from .common import emit_event
from .full_gemma4_loader import LoadedSplitGemma4Bundle
from .guard_rsi import (
    ConversationalFeelTracker,
    answers_match_strict,
    extract_strict_final_verdict,
    strip_think_block,
)
from .intel_b50_coproc import ArcB50ClientBridge, compute_rendered_aesthetic_metrics_xpu
from .sandbox_verifiers import (
    render_html_playwright_and_check_dom,
    render_svg_to_rgb_tensor,
    verify_deepswe_patch_or_code,
    verify_hdl_rtl_code,
)

_TURN_END_MARKERS: tuple[str, ...] = ("<turn|>", "<eos>", "<end_of_turn>")
_STRIP_SPECIAL_TOKENS: tuple[str, ...] = (
    "<bos>",
    "<eos>",
    "<pad>",
    "<unk>",
    "<turn|>",
    "<|turn>",
    "<|think|>",
    "<|channel>",
    "<channel|>",
)


def build_ddr5_offloaded_kv_cache(
    model: Any,
    *,
    device: torch.device,
    offload_all_layers: bool = False,
) -> Any | None:
    """Create a System DDR5 RAM offloaded KV cache for Gemma 4's 30-layer hybrid architecture.

    On `transformers >= 5.x`, `DynamicCache(config=model.config, offloading=True)` asynchronously
    streams inactive KV states to host DDR5 RAM over `prefetch_stream` (`non_blocking=True`):
    - `offload_only_non_sliding=True` keeps the 25 bounded `1,024`-token sliding-window layers hot in
      GDDR7 (`~100 MB` at `BS=1`) while streaming the 5 unbounded global GQA layers (`5, 11, 17, 23, 29`)
      from 62 GiB DDR5 RAM 5 layers ahead (`0` PCIe stall, `0` unbounded VRAM growth up to `16K+` ctx!).
    - `offload_all_layers=True` (`offload_only_non_sliding=False`) offloads ALL 30 layers to DDR5 RAM
      so batched generation (`BS=4..8`) uses `< 50 MB` active GPU KV VRAM.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        from transformers import cache_utils

        dyn_cls = getattr(cache_utils, "DynamicCache", None)
        if dyn_cls is not None:
            sig = inspect.signature(dyn_cls.__init__)
            if "offloading" in sig.parameters:
                cfg = getattr(model, "config", None)
                return dyn_cls(
                    config=cfg,
                    offloading=True,
                    offload_only_non_sliding=(not offload_all_layers),
                )
        off_cls = getattr(cache_utils, "OffloadedCache", None)
        if off_cls is not None:
            return off_cls()
    except Exception:
        return None
    return None


def decode_gemma4_generation(tokenizer: Any, gen_ids: torch.Tensor | Sequence[int]) -> str:
    """Decode generated token IDs while preserving & normalizing both Gemma-4 `<|channel>thought...<channel|>`
    and `<think>...</think>` blocks before stripping control tokens.
    """
    try:
        raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
    except Exception:
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return str(raw).strip()

    raw = str(raw)
    # Truncate cleanly at the first end-of-turn marker (prevents right-side batch pad spillover)
    cut_idx = len(raw)
    for m in _TURN_END_MARKERS:
        pos = raw.find(m)
        if pos != -1 and pos < cut_idx:
            cut_idx = pos
    raw = raw[:cut_idx]

    # Normalize closed `<|channel>thought ... <channel|>` -> `<think>...</think>\n`
    def _norm_chan(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if not inner:
            return ""
        return f"<think>\n{inner}\n</think>\n"

    raw = re.sub(r"<\|channel>thought\s*(.*?)<channel\|>", _norm_chan, raw, flags=re.DOTALL)
    # Normalize unclosed `<|channel>thought ...` -> `<think>\n...`
    if "<|channel>thought" in raw:
        raw = re.sub(r"<\|channel>thought\s*", "<think>\n", raw)

    for sp in _STRIP_SPECIAL_TOKENS:
        if sp in raw:
            raw = raw.replace(sp, "")
    return raw.strip()


def _detect_unclosed_thinking_suffix(raw_decoded_no_skip: str) -> str | None:
    """If Phase-1 generation hit `max_new_tokens` while still inside `<|channel>thought` or `<think>`
    (and without emitting a turn-end token), return the exact closing tag string to inject for `s1`
    Phase-2 answer continuation.
    """
    for m in _TURN_END_MARKERS:
        if m in raw_decoded_no_skip:
            return None

    low = raw_decoded_no_skip.lower()
    chan_open = raw_decoded_no_skip.rfind("<|channel>thought") > raw_decoded_no_skip.rfind("<channel|>")
    think_open = low.rfind("<think>") > low.rfind("</think>")

    if chan_open and think_open:
        return "\n</think><channel|>\n"
    if chan_open:
        return "<channel|>\n"
    if think_open:
        return "\n</think>\n"
    return None


def _render_chat_prompt(tokenizer: Any, prompt: str, *, system_harness: str, enable_thinking: bool) -> str:
    full_user = f"{system_harness.strip()}\n\n{prompt.strip()}".strip() if system_harness.strip() else prompt.strip()
    messages = [{"role": "user", "content": full_user}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _resolve_model_input_device(model: Any) -> torch.device:
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb is not None and hasattr(emb, "weight"):
        return emb.weight.device
    for p in model.parameters():
        if p.is_cuda:
            return p.device
    return next(model.parameters()).device


@torch.no_grad()
def generate_gemma4_reply(
    bundle: LoadedSplitGemma4Bundle,
    prompt: str,
    *,
    image: Any = None,
    system_harness: str = "",
    enable_thinking: bool = True,
    max_new_tokens: int = 2048,
    guaranteed_answer_tokens: int | None = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
    do_sample: bool | None = None,
    offload_kv_to_ddr5: bool = True,
    offload_all_kv_layers: bool = False,
) -> str:
    """Generate a reply from `bundle.model` with:
    1. **DDR5 System RAM KV-Cache Offloading** (`DynamicCache(..., offloading=True)`), allowing `12K-16K`
       total context without growing Blackwell GDDR7 KV memory.
    2. **Two-Phase `s1` `<think>` Budget Forcing**: if `enable_thinking=True` and Phase 1 exhausts
       `max_new_tokens` before closing `</think>` / `<channel|>`, automatically injects the closing
       thought delimiter (reusing the DDR5-offloaded KV cache with zero re-prefill!) and generates up to
       `guaranteed_answer_tokens` of clean post-think code/patch/answer.
    3. **Controllable Stochastic Sampling & Native Multimodal Vision**: supports `temperature`/`top_p`
       on-policy rollouts (FTPO, GUARD RSI, `HFE` 16-draw `family pass^4`) and PIL/tensor `image` inputs.
    """
    model = bundle.model
    tok = bundle.tokenizer
    proc = getattr(bundle, "processor", None)
    was_training = model.training
    model.eval()

    eff_sample = bool(do_sample) if do_sample is not None else (float(temperature) > 0.0)
    sampling_kw: dict[str, Any] = (
        {"do_sample": True, "temperature": max(1e-4, float(temperature)), "top_p": float(top_p)}
        if eff_sample
        else {"do_sample": False}
    )

    if guaranteed_answer_tokens is None:
        if enable_thinking and max_new_tokens >= 512:
            guaranteed_answer_tokens = max(512, min(2048, (max_new_tokens * 2) // 3))
        else:
            guaranteed_answer_tokens = 0

    try:
        dev = _resolve_model_input_device(model)
        if image is not None and proc is not None:
            full_user = f"{system_harness.strip()}\n\n{prompt.strip()}".strip() if system_harness.strip() else prompt.strip()
            mm_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": full_user}]}]
            try:
                mm_txt = proc.apply_chat_template(mm_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
            except Exception:
                mm_txt = proc.apply_chat_template(mm_msgs, tokenize=False, add_generation_prompt=True)
            raw_enc = proc(text=mm_txt, images=[image], return_tensors="pt")
            enc: dict[str, Any] = {}
            for k, v in raw_enc.items():
                if hasattr(v, "to"):
                    enc[k] = v.to(device=dev, dtype=torch.bfloat16) if (v.is_floating_point() and dev.type == "cuda") else v.to(dev)
                else:
                    enc[k] = v
        else:
            rendered = _render_chat_prompt(tok, prompt, system_harness=system_harness, enable_thinking=enable_thinking)
            raw_enc = tok(rendered, return_tensors="pt")
            enc = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in raw_enc.items()}
        in_len = int(enc["input_ids"].shape[1])
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

        def _true_free_gddr7_bytes(d: torch.device) -> int:
            if d.type != "cuda" or not torch.cuda.is_available():
                return 0
            free_drv, _ = torch.cuda.mem_get_info(d)
            free_pool = max(0, torch.cuda.memory_reserved(d) - torch.cuda.memory_allocated(d))
            return int(free_drv + free_pool)

        def _has_abundant_gddr7_kv_headroom() -> bool:
            return _true_free_gddr7_bytes(dev) >= int(4.5 * (1024**3))

        def _run_phase1(use_all_offload: bool) -> tuple[torch.Tensor, Any]:
            eff_offload = offload_kv_to_ddr5 and (use_all_offload or not _has_abundant_gddr7_kv_headroom())
            cache_obj = (
                build_ddr5_offloaded_kv_cache(model, device=dev, offload_all_layers=use_all_offload)
                if eff_offload
                else None
            )
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                **sampling_kw,
                "use_cache": True,
                "pad_token_id": pad_id,
                "return_dict_in_generate": True,
            }
            if cache_obj is not None:
                gen_kwargs["past_key_values"] = cache_obj
            try:
                out = model.generate(**enc, **gen_kwargs)
            except TypeError:
                gen_kwargs.pop("past_key_values", None)
                gen_kwargs.pop("return_dict_in_generate", None)
                seq_only = model.generate(**enc, **gen_kwargs)
                return seq_only, None
            if isinstance(out, torch.Tensor):
                return out, None
            return out.sequences, getattr(out, "past_key_values", cache_obj)

        try:
            seq_ids, past_kv = _run_phase1(offload_all_kv_layers)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            seq_ids, past_kv = _run_phase1(True)

        gen_slice = seq_ids[0, in_len:]
        if enable_thinking and guaranteed_answer_tokens > 0:
            try:
                raw_phase1 = str(tok.decode(gen_slice, skip_special_tokens=False))
            except Exception:
                raw_phase1 = str(tok.decode(gen_slice, skip_special_tokens=True))
            close_suffix = _detect_unclosed_thinking_suffix(raw_phase1)
            if close_suffix is not None:
                close_ids = tok.encode(close_suffix, add_special_tokens=False)
                if close_ids:
                    ext_tensor = torch.tensor([close_ids], dtype=seq_ids.dtype, device=dev)
                    ext_ids = torch.cat([seq_ids, ext_tensor], dim=1)
                    ext_mask = torch.ones_like(ext_ids, dtype=torch.long, device=dev)
                    p2_kwargs: dict[str, Any] = {
                        "input_ids": ext_ids,
                        "attention_mask": ext_mask,
                        "max_new_tokens": guaranteed_answer_tokens,
                        **sampling_kw,
                        "use_cache": True,
                        "pad_token_id": pad_id,
                    }
                    try:
                        if past_kv is not None:
                            seq_ids = model.generate(**p2_kwargs, past_key_values=past_kv)
                        else:
                            fresh_kv = build_ddr5_offloaded_kv_cache(model, device=dev, offload_all_layers=True)
                            if fresh_kv is not None:
                                seq_ids = model.generate(**p2_kwargs, past_key_values=fresh_kv)
                            else:
                                seq_ids = model.generate(**p2_kwargs)
                    except Exception:
                        fresh_kv = build_ddr5_offloaded_kv_cache(model, device=dev, offload_all_layers=True)
                        if fresh_kv is not None:
                            seq_ids = model.generate(**p2_kwargs, past_key_values=fresh_kv)
                        else:
                            seq_ids = model.generate(**p2_kwargs)
                    gen_slice = seq_ids[0, in_len:]

        del past_kv
        return decode_gemma4_generation(tok, gen_slice)
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def generate_gemma4_replies_batched(
    bundle: LoadedSplitGemma4Bundle,
    prompts: Sequence[str],
    *,
    system_harness: str = "",
    enable_thinking: bool = True,
    max_new_tokens: int = 2048,
    guaranteed_answer_tokens: int | None = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
    do_sample: bool | None = None,
    batch_size: int = 4,
    offload_kv_to_ddr5: bool = True,
) -> list[str]:
    """High-throughput batched NVFP4 generation using left-padding + System DDR5 RAM KV-cache offload
    + Two-Phase `s1` `<think>` budget forcing + controllable `temperature`/`top_p` + automatic OOM splitting.
    """
    if not prompts:
        return []
    if len(prompts) == 1 or batch_size <= 1:
        return [
            generate_gemma4_reply(
                bundle,
                p,
                system_harness=system_harness,
                enable_thinking=enable_thinking,
                max_new_tokens=max_new_tokens,
                guaranteed_answer_tokens=guaranteed_answer_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                offload_kv_to_ddr5=offload_kv_to_ddr5,
            )
            for p in prompts
        ]

    model = bundle.model
    tok = bundle.tokenizer
    was_training = model.training
    prev_pad_side = getattr(tok, "padding_side", "right")
    prev_pad_tok = getattr(tok, "pad_token", None)
    model.eval()

    eff_sample = bool(do_sample) if do_sample is not None else (float(temperature) > 0.0)
    sampling_kw: dict[str, Any] = (
        {"do_sample": True, "temperature": max(1e-4, float(temperature)), "top_p": float(top_p)}
        if eff_sample
        else {"do_sample": False}
    )

    if guaranteed_answer_tokens is None:
        guaranteed_answer_tokens = max(512, min(2048, (max_new_tokens * 2) // 3)) if (enable_thinking and max_new_tokens >= 512) else 0

    results: list[str] = []
    try:
        tok.padding_side = "left"
        if tok.pad_token_id is None and tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        dev = _resolve_model_input_device(model)

        idx = 0
        cur_bs = max(1, int(batch_size))
        while idx < len(prompts):
            sub_prompts = list(prompts[idx : idx + cur_bs])
            if len(sub_prompts) == 1:
                results.append(
                    generate_gemma4_reply(
                        bundle,
                        sub_prompts[0],
                        system_harness=system_harness,
                        enable_thinking=enable_thinking,
                        max_new_tokens=max_new_tokens,
                        guaranteed_answer_tokens=guaranteed_answer_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        do_sample=do_sample,
                        offload_kv_to_ddr5=offload_kv_to_ddr5,
                        offload_all_kv_layers=True,
                    )
                )
                idx += 1
                continue

            try:
                rendered_batch = [
                    _render_chat_prompt(tok, p, system_harness=system_harness, enable_thinking=enable_thinking)
                    for p in sub_prompts
                ]
                raw_b_enc = tok(rendered_batch, return_tensors="pt", padding=True)
                enc = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in raw_b_enc.items()}
                in_len = int(enc["input_ids"].shape[1])
                free_gddr7 = (
                    int(torch.cuda.mem_get_info(dev)[0] + max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)))
                    if (dev.type == "cuda" and torch.cuda.is_available())
                    else 0
                )
                gddr7_kv_ok = free_gddr7 >= int(max(4.5, 0.40 * len(sub_prompts)) * (1024**3))
                kv_cache = (
                    build_ddr5_offloaded_kv_cache(model, device=dev, offload_all_layers=(len(sub_prompts) >= 3))
                    if (offload_kv_to_ddr5 and not gddr7_kv_ok)
                    else None
                )
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    **sampling_kw,
                    "use_cache": True,
                    "pad_token_id": pad_id,
                }
                if kv_cache is not None:
                    gen_kwargs["past_key_values"] = kv_cache
                seq_batch = model.generate(**enc, **gen_kwargs)
                del kv_cache

                batch_replies: list[str | None] = [None] * len(sub_prompts)
                p2_indices: list[int] = []
                p2_seqs: list[torch.Tensor] = []
                p2_orig_lens: list[int] = []

                for b_i in range(len(sub_prompts)):
                    gen_slice = seq_batch[b_i, in_len:]
                    raw_i = str(tok.decode(gen_slice, skip_special_tokens=False))
                    close_suf = _detect_unclosed_thinking_suffix(raw_i) if (enable_thinking and guaranteed_answer_tokens > 0) else None
                    if close_suf is not None:
                        non_pad = seq_batch[b_i][seq_batch[b_i] != pad_id]
                        close_ids = tok.encode(close_suf, add_special_tokens=False)
                        ext_1d = torch.cat(
                            [non_pad, torch.tensor(close_ids, dtype=seq_batch.dtype, device=dev)], dim=0
                        )
                        p2_indices.append(b_i)
                        p2_seqs.append(ext_1d)
                        p2_orig_lens.append(int((enc["input_ids"][b_i] != pad_id).sum().item()))
                    else:
                        batch_replies[b_i] = decode_gemma4_generation(tok, gen_slice)

                if p2_indices:
                    max_p2 = max(int(t.shape[0]) for t in p2_seqs)
                    p2_ids = torch.full((len(p2_seqs), max_p2), pad_id, dtype=seq_batch.dtype, device=dev)
                    p2_mask = torch.zeros((len(p2_seqs), max_p2), dtype=torch.long, device=dev)
                    for r_i, t_1d in enumerate(p2_seqs):
                        L_r = int(t_1d.shape[0])
                        p2_ids[r_i, max_p2 - L_r :] = t_1d
                        p2_mask[r_i, max_p2 - L_r :] = 1
                    p2_free_gddr7 = (
                        int(torch.cuda.mem_get_info(dev)[0] + max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)))
                        if (dev.type == "cuda" and torch.cuda.is_available())
                        else 0
                    )
                    p2_gddr7_ok = p2_free_gddr7 >= int(max(4.5, 0.45 * len(p2_seqs)) * (1024**3))
                    p2_kv = (
                        build_ddr5_offloaded_kv_cache(model, device=dev, offload_all_layers=True)
                        if (offload_kv_to_ddr5 and not p2_gddr7_ok)
                        else None
                    )
                    p2_kw: dict[str, Any] = {
                        "input_ids": p2_ids,
                        "attention_mask": p2_mask,
                        "max_new_tokens": guaranteed_answer_tokens,
                        **sampling_kw,
                        "use_cache": True,
                        "pad_token_id": pad_id,
                    }
                    if p2_kv is not None:
                        p2_kw["past_key_values"] = p2_kv
                    p2_out = model.generate(**p2_kw)
                    del p2_kv, p2_ids, p2_mask
                    for r_i, b_i in enumerate(p2_indices):
                        pad_left = max_p2 - int(p2_seqs[r_i].shape[0])
                        ans_start = pad_left + p2_orig_lens[r_i]
                        batch_replies[b_i] = decode_gemma4_generation(tok, p2_out[r_i, ans_start:])
                    del p2_out

                results.extend(r or "" for r in batch_replies)
                del seq_batch, enc
                idx += len(sub_prompts)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if cur_bs > 1:
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise
        return results
    finally:
        tok.padding_side = prev_pad_side
        if prev_pad_tok is None and getattr(tok, "pad_token", None) is not None and tok.pad_token == tok.eos_token:
            pass
        if was_training:
            model.train()


def _sample_stratified_deterministic(
    pool: Sequence[dict[str, Any]],
    *,
    max_items: int,
    seed: int,
    stratify_keys: Sequence[str] = ("repo", "category", "subject", "dialect", "label", "lang"),
) -> list[dict[str, Any]]:
    """Draw a seed-locked stratified random sample of `max_items` items from `pool` without replacement."""
    if len(pool) <= max_items:
        out = list(pool)
        random.Random(seed).shuffle(out)
        return out

    rng = random.Random(seed)
    chosen_key: str | None = None
    for k in stratify_keys:
        distinct = {str(r.get(k, "")).strip() for r in pool if str(r.get(k, "")).strip()}
        if len(distinct) >= 2:
            chosen_key = k
            break

    if chosen_key is None:
        return rng.sample(list(pool), max_items)

    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in pool:
        b = str(r.get(chosen_key, "_other")).strip() or "_other"
        buckets.setdefault(b, []).append(r)

    bucket_names = sorted(buckets.keys())
    rng.shuffle(bucket_names)
    for b in bucket_names:
        rng.shuffle(buckets[b])

    sampled: list[dict[str, Any]] = []
    cursors = {b: 0 for b in bucket_names}
    while len(sampled) < max_items:
        progressed = False
        for b in bucket_names:
            c = cursors[b]
            if c < len(buckets[b]):
                sampled.append(buckets[b][c])
                cursors[b] = c + 1
                progressed = True
                if len(sampled) >= max_items:
                    break
        if not progressed:
            break
    return sampled


def _load_hf_eval_rows(
    repo_id: str,
    *,
    split: str = "test",
    max_items: int = 24,
    pool_size: int = 320,
    sample_seed: int = 41026,
    filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    hf_token: str | None = None,
) -> list[dict[str, Any]]:
    """Stream a broad pool (`pool_size` rows) from Hugging Face and draw a deterministic,
    repo/category-stratified random sample of `max_items` questions (`sample_seed=41026`).
    """
    from datasets import load_dataset

    target_pool = max(pool_size, max_items * 8)
    repo_seed = int(sample_seed) ^ (zlib.crc32(repo_id.encode("utf-8")) & 0x7FFFFFFF)
    seen_splits: set[str] = set()

    for cand_split in (split, "test", "Gold", "validation", "public", "train"):
        if cand_split in seen_splits:
            continue
        seen_splits.add(cand_split)
        try:
            ds = load_dataset(repo_id, split=cand_split, streaming=True, token=hf_token or None)
            pool: list[dict[str, Any]] = []
            scanned = 0
            for row in ds:
                scanned += 1
                if isinstance(row, dict) and (filter_fn is None or filter_fn(row)):
                    pool.append(row)
                if len(pool) >= target_pool or scanned >= target_pool * 3:
                    break
            if pool:
                return _sample_stratified_deterministic(pool, max_items=max_items, seed=repo_seed)
        except Exception:
            continue
    return []


def _wilson_95_halfwidth(successes: float, n: int) -> float:
    if n <= 0:
        return 0.0
    p = max(0.0, min(1.0, successes / n))
    z = 1.96
    denom = 1.0 + (z * z) / n
    rad = max(0.0, (p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    return round((z * math.sqrt(rad)) / denom, 4)


# ---------------------------------------------------------------------------
# Expanded Zero-Contamination Executable Benchmark Pools
# ---------------------------------------------------------------------------

TERMINAL_BENCH_POOL: list[tuple[str, tuple[str, ...]]] = [
    (
        "Write a single POSIX/bash pipeline that finds all regular files under `/var/log/app` modified within the last 60 minutes, "
        "extracts lines matching `ERROR [0-9]{4}`, sorts unique error codes by descending frequency, and writes `count code` to `/tmp/err_summary.txt`.",
        ("find", "/var/log/app", "-mmin", "sort", "uniq", "/tmp/err_summary.txt"),
    ),
    (
        "Give a non-interactive Linux command using `ss` or `lsof` and `ps` to print only the PID and executable path of the process listening on TCP port `9091`.",
        ("9091",),
    ),
    (
        "Write an atomic bash snippet using `flock` on `/var/lock/deploy.lock` (timeout 10s) that verifies SHA256 of `/opt/pkg.tar.gz` against `/opt/pkg.sha256` before extracting to `/opt/release`.",
        ("flock", "sha256sum", "tar", "/opt/release"),
    ),
    (
        "Construct a `systemd-run --user --scope` invocation capping memory at `2G` and CPU quota at `150%` while running `python3 worker.py`.",
        ("systemd-run", "MemoryMax", "CPUQuota", "worker.py"),
    ),
    (
        "Write a non-interactive `git` command sequence to bisect between `v2.1.0` (good) and `HEAD` (bad) automatically using `pytest tests/test_auth.py` and then reset bisect state.",
        ("git bisect", "start", "run", "pytest", "reset"),
    ),
    (
        "Write a Linux `find` + `xargs` (null-delimited, whitespace-safe) command that strips debug symbols (`strip --strip-unneeded`) from all ELF shared libraries `*.so` under `/opt/lib` in parallel across 4 jobs.",
        ("find", "/opt/lib", "-print0", "xargs", "-0", "strip"),
    ),
    (
        "Write an `awk` command over `/proc/net/tcp` or `ss -tan` that counts TCP sockets grouped by connection state (`ESTAB`, `TIME-WAIT`, `LISTEN`) sorted numerically descending.",
        ("awk", "sort"),
    ),
    (
        "Write a bash snippet using `rsync` with checksum verification, partial transfer resume, and atomic `--delay-updates` to mirror `/srv/build/` to `deploy@10.0.4.12:/srv/live/` excluding `*.tmp`.",
        ("rsync", "--checksum", "--delay-updates", "--exclude", "10.0.4.12"),
    ),
    (
        "Write a `jq` command that reads newline-delimited JSON logs from `/var/log/api.jsonl`, filters entries with `.status >= 500` and `.latency_ms > 250`, and outputs `[.ts, .route, .latency_ms] | @tsv`.",
        ("jq", "status", "latency_ms", "@tsv", "/var/log/api.jsonl"),
    ),
    (
        "Give a Linux command using `openssl x509` to inspect `/etc/tls/server.crt` and exit non-zero if the certificate expires within the next `604800` seconds (7 days).",
        ("openssl", "x509", "-checkend", "604800", "/etc/tls/server.crt"),
    ),
    (
        "Write a POSIX shell pipeline using `tar` and `zstd` (`-T0 -19`) to archive `/var/lib/pgdata` excluding `pg_wal/*` while simultaneously computing a tee'd `sha256sum` into `/backups/pg.tar.zst.sha256`.",
        ("tar", "--exclude", "zstd", "tee", "sha256sum"),
    ),
    (
        "Construct an `ip` + `tc` Linux traffic-control snippet adding `25ms` simulated network latency (`netem delay 25ms`) on interface `eth0` and show the teardown `tc qdisc del` command.",
        ("tc", "qdisc", "netem", "delay", "25ms", "eth0"),
    ),
]

DEEPSWE_EXEC_POOL: list[dict[str, Any]] = [
    {
        "id": "dag_isolated_nodes",
        "lang": "python",
        "prompt": (
            "Fix the bug in `scheduler/dag.py` where `topological_order(nodes, edges)` drops isolated nodes that have zero incoming "
            "and zero outgoing edges (`nodes` parameter is ignored when building `indeg`). Output either a unified `diff` patch "
            "against `scheduler/dag.py` or the complete corrected `scheduler/dag.py`.\n\n"
            "```python\n# scheduler/dag.py\nfrom collections import deque\n\n"
            "def topological_order(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:\n"
            "    adj = {}\n    indeg = {}\n"
            "    for u, v in edges:\n"
            "        adj.setdefault(u, []).append(v)\n"
            "        indeg[u] = indeg.get(u, 0)\n"
            "        indeg[v] = indeg.get(v, 0) + 1\n"
            "    q = deque(sorted(k for k, d in indeg.items() if d == 0))\n"
            "    out = []\n"
            "    while q:\n"
            "        cur = q.popleft()\n        out.append(cur)\n"
            "        for nxt in sorted(adj.get(cur, ())):\n"
            "            indeg[nxt] -= 1\n"
            "            if indeg[nxt] == 0:\n                q.append(nxt)\n"
            "    if len(out) != len(indeg):\n        raise ValueError('cycle detected')\n"
            "    return out\n```"
        ),
        "repo_files": {
            "scheduler/dag.py": (
                "from collections import deque\n\n"
                "def topological_order(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:\n"
                "    adj = {}\n    indeg = {}\n"
                "    for u, v in edges:\n"
                "        adj.setdefault(u, []).append(v)\n"
                "        indeg[u] = indeg.get(u, 0)\n"
                "        indeg[v] = indeg.get(v, 0) + 1\n"
                "    q = deque(sorted(k for k, d in indeg.items() if d == 0))\n"
                "    out = []\n"
                "    while q:\n"
                "        cur = q.popleft()\n        out.append(cur)\n"
                "        for nxt in sorted(adj.get(cur, ())):\n"
                "            indeg[nxt] -= 1\n"
                "            if indeg[nxt] == 0:\n                q.append(nxt)\n"
                "    if len(out) != len(indeg):\n        raise ValueError('cycle detected')\n"
                "    return out\n"
            ),
            "test_dag.py": (
                "from scheduler.dag import topological_order\n"
                "assert set(topological_order(['a', 'b', 'c'], [('a', 'b')])) == {'a', 'b', 'c'}\n"
                "res = topological_order(['a', 'b', 'c'], [('a', 'b')])\n"
                "assert res.index('a') < res.index('b')\n"
                "try:\n    topological_order(['x', 'y'], [('x', 'y'), ('y', 'x')])\n    raise AssertionError('cycle')\nexcept ValueError:\n    pass\n"
            ),
        },
        "target_relpath": "scheduler/dag.py",
        "test_cmd": ["python3", "-B", "test_dag.py"],
    },
    {
        "id": "ttl_lru_overwrite",
        "lang": "python",
        "prompt": (
            "Fix the subtle eviction bug in `cache/ttl_lru.py` where updating an existing key in `put(key, val, now)` fails to "
            "move `key` to the most-recently-used end AND evicts an existing entry even when `key` was already present at capacity. "
            "Output a unified `diff` patch or the complete `cache/ttl_lru.py`.\n\n"
            "```python\n# cache/ttl_lru.py\nfrom collections import OrderedDict\n\n"
            "class TtlLruCache:\n"
            "    def __init__(self, capacity: int, ttl: float) -> None:\n"
            "        self.capacity = capacity\n        self.ttl = ttl\n"
            "        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()\n\n"
            "    def get(self, key: str, now: float) -> object | None:\n"
            "        if key not in self._store:\n            return None\n"
            "        val, exp = self._store[key]\n"
            "        if now >= exp:\n            del self._store[key]\n            return None\n"
            "        self._store.move_to_end(key)\n        return val\n\n"
            "    def put(self, key: str, val: object, now: float) -> None:\n"
            "        if len(self._store) >= self.capacity:\n"
            "            self._store.popitem(last=False)\n"
            "        self._store[key] = (val, now + self.ttl)\n```"
        ),
        "repo_files": {
            "cache/ttl_lru.py": (
                "from collections import OrderedDict\n\n"
                "class TtlLruCache:\n"
                "    def __init__(self, capacity: int, ttl: float) -> None:\n"
                "        self.capacity = capacity\n        self.ttl = ttl\n"
                "        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()\n\n"
                "    def get(self, key: str, now: float) -> object | None:\n"
                "        if key not in self._store:\n            return None\n"
                "        val, exp = self._store[key]\n"
                "        if now >= exp:\n            del self._store[key]\n            return None\n"
                "        self._store.move_to_end(key)\n        return val\n\n"
                "    def put(self, key: str, val: object, now: float) -> None:\n"
                "        if len(self._store) >= self.capacity:\n"
                "            self._store.popitem(last=False)\n"
                "        self._store[key] = (val, now + self.ttl)\n"
            ),
            "test_cache.py": (
                "from cache.ttl_lru import TtlLruCache\n"
                "c = TtlLruCache(2, ttl=10.0)\n"
                "c.put('a', 1, now=0.0)\nc.put('b', 2, now=1.0)\nc.put('a', 10, now=2.0)\n"
                "assert c.get('a', now=3.0) == 10\nassert c.get('b', now=3.0) == 2\n"
                "c.put('c', 3, now=4.0)\nassert c.get('b', now=5.0) is None and c.get('a', now=5.0) == 10\n"
            ),
        },
        "target_relpath": "cache/ttl_lru.py",
        "test_cmd": ["python3", "-B", "test_cache.py"],
    },
    {
        "id": "rust_bounded_lru",
        "lang": "rust",
        "prompt": (
            "In Rust (`sol.rs`), implement `pub struct BoundedLru<K, V>` with `pub fn new(cap: usize) -> Self`, "
            "`pub fn put(&mut self, k: K, v: V)`, and `pub fn get(&mut self, k: &K) -> Option<&V>` where `K: Eq + std::hash::Hash + Clone` "
            "so accessing or updating a key promotes it to most-recently-used and exceeding `cap` evicts the least-recently-used entry. "
            "Include only standard library types in a single ```rust code block."
        ),
        "repo_files": {
            "test_runner.rs": (
                "mod sol;\nuse sol::BoundedLru;\n"
                "fn main() {\n"
                "    let mut lru = BoundedLru::new(2);\n"
                "    lru.put(\"a\", 1);\n    lru.put(\"b\", 2);\n"
                "    assert_eq!(lru.get(&\"a\"), Some(&1));\n"
                "    lru.put(\"c\", 3);\n"
                "    assert_eq!(lru.get(&\"b\"), None);\n"
                "    assert_eq!(lru.get(&\"a\"), Some(&1));\n"
                "    assert_eq!(lru.get(&\"c\"), Some(&3));\n}\n"
            )
        },
        "target_relpath": "sol.rs",
        "test_cmd": ["bash", "-c", "rustc --edition 2021 test_runner.rs -o test_runner && ./test_runner"],
    },
    {
        "id": "http_byte_range",
        "lang": "python",
        "prompt": (
            "Fix the HTTP range-header parser bug in `net/range_parse.py` where suffix byte ranges like `'bytes=-500'` on a "
            "file of `size = 1200` raise `ValueError` instead of returning `(700, 1199)` (clamped to `(0, size - 1)` when suffix >= size), "
            "and reject inverted ranges like `'bytes=800-400'` or `start >= size`. Output a unified `diff` or complete `net/range_parse.py`.\n\n"
            "```python\n# net/range_parse.py\ndef parse_byte_range(header: str, size: int) -> tuple[int, int]:\n"
            "    if size <= 0 or not header.startswith('bytes='):\n        raise ValueError('invalid range')\n"
            "    spec = header[len('bytes='):].strip()\n"
            "    start_s, end_s = spec.split('-', 1)\n"
            "    start = int(start_s)\n"
            "    end = min(size - 1, int(end_s)) if end_s else size - 1\n"
            "    return (start, end)\n```"
        ),
        "repo_files": {
            "net/range_parse.py": (
                "def parse_byte_range(header: str, size: int) -> tuple[int, int]:\n"
                "    if size <= 0 or not header.startswith('bytes='):\n        raise ValueError('invalid range')\n"
                "    spec = header[len('bytes='):].strip()\n"
                "    start_s, end_s = spec.split('-', 1)\n"
                "    start = int(start_s)\n"
                "    end = min(size - 1, int(end_s)) if end_s else size - 1\n"
                "    return (start, end)\n"
            ),
            "test_range.py": (
                "from net.range_parse import parse_byte_range\n"
                "assert parse_byte_range('bytes=0-499', 1200) == (0, 499)\n"
                "assert parse_byte_range('bytes=500-', 1200) == (500, 1199)\n"
                "assert parse_byte_range('bytes=-500', 1200) == (700, 1199)\n"
                "assert parse_byte_range('bytes=-5000', 1200) == (0, 1199)\n"
                "for bad in ('bytes=800-400', 'bytes=1200-1300', 'bytes=-0'):\n"
                "    try:\n        parse_byte_range(bad, 1200)\n        raise AssertionError(bad)\n    except ValueError:\n        pass\n"
            ),
        },
        "target_relpath": "net/range_parse.py",
        "test_cmd": ["python3", "-B", "test_range.py"],
    },
    {
        "id": "json_pointer_rfc6901",
        "lang": "python",
        "prompt": (
            "Fix the RFC 6901 JSON Pointer unescaping bug in `jsonptr/resolve.py` where `'~0'` is replaced BEFORE `'~1'`, "
            "corrupting `'~01'` into `'/'` instead of `'~1'`, and handle root pointer `''` returning `doc` directly. "
            "Output a unified `diff` or complete `jsonptr/resolve.py`.\n\n"
            "```python\n# jsonptr/resolve.py\ndef resolve_pointer(doc: object, pointer: str) -> object:\n"
            "    if not pointer.startswith('/'):\n        raise ValueError('invalid pointer')\n"
            "    cur = doc\n"
            "    for raw_tok in pointer.lstrip('/').split('/'):\n"
            "        tok = raw_tok.replace('~0', '~').replace('~1', '/')\n"
            "        if isinstance(cur, list):\n            cur = cur[int(tok)]\n"
            "        elif isinstance(cur, dict):\n            cur = cur[tok]\n"
            "        else:\n            raise KeyError(tok)\n"
            "    return cur\n```"
        ),
        "repo_files": {
            "jsonptr/resolve.py": (
                "def resolve_pointer(doc: object, pointer: str) -> object:\n"
                "    if not pointer.startswith('/'):\n        raise ValueError('invalid pointer')\n"
                "    cur = doc\n"
                "    for raw_tok in pointer.lstrip('/').split('/'):\n"
                "        tok = raw_tok.replace('~0', '~').replace('~1', '/')\n"
                "        if isinstance(cur, list):\n            cur = cur[int(tok)]\n"
                "        elif isinstance(cur, dict):\n            cur = cur[tok]\n"
                "        else:\n            raise KeyError(tok)\n"
                "    return cur\n"
            ),
            "test_ptr.py": (
                "from jsonptr.resolve import resolve_pointer\n"
                "d = {'a/b': {'~1': 42, '': 7}, '': [10, 20]}\n"
                "assert resolve_pointer(d, '') == d\n"
                "assert resolve_pointer(d, '/a~1b/~01') == 42\n"
                "assert resolve_pointer(d, '/a~1b/') == 7\n"
                "assert resolve_pointer(d, '//1') == 20\n"
            ),
        },
        "target_relpath": "jsonptr/resolve.py",
        "test_cmd": ["python3", "-B", "test_ptr.py"],
    },
    {
        "id": "sliding_rate_limiter",
        "lang": "python",
        "prompt": (
            "Fix the boundary bug in `ratelimit/sliding.py` where `allow(key, now)` uses `now - ts > self.window` instead of "
            "`now - ts >= self.window` (preventing exact-window-expiry requests at `t = window` from being admitted) and mutates "
            "timestamps even when a request is rejected. Output a unified `diff` or complete `ratelimit/sliding.py`.\n\n"
            "```python\n# ratelimit/sliding.py\nfrom collections import deque\n\n"
            "class SlidingWindowLimiter:\n"
            "    def __init__(self, limit: int, window: float) -> None:\n"
            "        self.limit = limit\n        self.window = window\n"
            "        self._hits: dict[str, deque[float]] = {}\n\n"
            "    def allow(self, key: str, now: float) -> bool:\n"
            "        q = self._hits.setdefault(key, deque())\n"
            "        while q and (now - q[0] > self.window):\n"
            "            q.popleft()\n"
            "        q.append(now)\n"
            "        return len(q) <= self.limit\n```"
        ),
        "repo_files": {
            "ratelimit/sliding.py": (
                "from collections import deque\n\n"
                "class SlidingWindowLimiter:\n"
                "    def __init__(self, limit: int, window: float) -> None:\n"
                "        self.limit = limit\n        self.window = window\n"
                "        self._hits: dict[str, deque[float]] = {}\n\n"
                "    def allow(self, key: str, now: float) -> bool:\n"
                "        q = self._hits.setdefault(key, deque())\n"
                "        while q and (now - q[0] > self.window):\n"
                "            q.popleft()\n"
                "        q.append(now)\n"
                "        return len(q) <= self.limit\n"
            ),
            "test_rl.py": (
                "from ratelimit.sliding import SlidingWindowLimiter\n"
                "rl = SlidingWindowLimiter(limit=2, window=10.0)\n"
                "assert rl.allow('u', 0.0) is True\n"
                "assert rl.allow('u', 5.0) is True\n"
                "assert rl.allow('u', 6.0) is False\n"
                "assert rl.allow('u', 10.0) is True\n"
            ),
        },
        "target_relpath": "ratelimit/sliding.py",
        "test_cmd": ["python3", "-B", "test_rl.py"],
    },
    {
        "id": "semver_prerelease",
        "lang": "python",
        "prompt": (
            "Fix `versioning/semver.py` so `compare_semver(a, b)` follows SemVer 2.0: a normal release `'1.0.0'` has HIGHER "
            "precedence than a pre-release `'1.0.0-alpha.1'`, and numeric pre-release identifiers compare as integers (`'1.0.0-rc.2' < '1.0.0-rc.10'`). "
            "Return `-1`, `0`, or `1`. Output a unified `diff` or complete `versioning/semver.py`.\n\n"
            "```python\n# versioning/semver.py\ndef compare_semver(a: str, b: str) -> int:\n"
            "    pa = a.split('-', 1)\n    pb = b.split('-', 1)\n"
            "    ma = tuple(int(x) for x in pa[0].split('.'))\n"
            "    mb = tuple(int(x) for x in pb[0].split('.'))\n"
            "    if ma != mb:\n        return -1 if ma < mb else 1\n"
            "    ra = pa[1] if len(pa) > 1 else ''\n"
            "    rb = pb[1] if len(pb) > 1 else ''\n"
            "    if ra == rb:\n        return 0\n"
            "    return -1 if ra < rb else 1\n```"
        ),
        "repo_files": {
            "versioning/semver.py": (
                "def compare_semver(a: str, b: str) -> int:\n"
                "    pa = a.split('-', 1)\n    pb = b.split('-', 1)\n"
                "    ma = tuple(int(x) for x in pa[0].split('.'))\n"
                "    mb = tuple(int(x) for x in pb[0].split('.'))\n"
                "    if ma != mb:\n        return -1 if ma < mb else 1\n"
                "    ra = pa[1] if len(pa) > 1 else ''\n"
                "    rb = pb[1] if len(pb) > 1 else ''\n"
                "    if ra == rb:\n        return 0\n"
                "    return -1 if ra < rb else 1\n"
            ),
            "test_semver.py": (
                "from versioning.semver import compare_semver\n"
                "assert compare_semver('1.0.0-alpha.1', '1.0.0') == -1\n"
                "assert compare_semver('1.0.0', '1.0.0-rc.1') == 1\n"
                "assert compare_semver('1.0.0-rc.2', '1.0.0-rc.10') == -1\n"
                "assert compare_semver('2.1.0', '2.1.0') == 0\n"
            ),
        },
        "target_relpath": "versioning/semver.py",
        "test_cmd": ["python3", "-B", "test_semver.py"],
    },
    {
        "id": "rust_ring_buffer",
        "lang": "rust",
        "prompt": (
            "In Rust (`ring.rs`), implement `pub struct RingBuf<T>` with `pub fn with_capacity(cap: usize) -> Self`, "
            "`pub fn push_overwrite(&mut self, item: T) -> Option<T>` (overwriting & returning the oldest element when full), "
            "`pub fn pop_front(&mut self) -> Option<T>`, and `pub fn len(&self) -> usize` using only `std` inside a ```rust block."
        ),
        "repo_files": {
            "test_ring.rs": (
                "mod ring;\nuse ring::RingBuf;\n"
                "fn main() {\n"
                "    let mut rb = RingBuf::with_capacity(2);\n"
                "    assert_eq!(rb.push_overwrite(10), None);\n"
                "    assert_eq!(rb.push_overwrite(20), None);\n"
                "    assert_eq!(rb.push_overwrite(30), Some(10));\n"
                "    assert_eq!(rb.len(), 2);\n"
                "    assert_eq!(rb.pop_front(), Some(20));\n"
                "    assert_eq!(rb.pop_front(), Some(30));\n"
                "    assert_eq!(rb.pop_front(), None);\n}\n"
            )
        },
        "target_relpath": "ring.rs",
        "test_cmd": ["bash", "-c", "rustc --edition 2021 test_ring.rs -o test_ring && ./test_ring"],
    },
    {
        "id": "wal_crc_framing",
        "lang": "python",
        "prompt": (
            "Fix `storage/wal.py` where `iter_valid_frames(blob)` crashes with `struct.error` or yields torn trailing bytes "
            "instead of stopping cleanly when a truncated tail record or CRC32 mismatch is encountered at the end of a crash log. "
            "Output a unified `diff` or complete `storage/wal.py`.\n\n"
            "```python\n# storage/wal.py\nimport struct, zlib\n\n"
            "def encode_frame(payload: bytes) -> bytes:\n"
            "    crc = zlib.crc32(payload) & 0xFFFFFFFF\n"
            "    return struct.pack('<II', len(payload), crc) + payload\n\n"
            "def iter_valid_frames(blob: bytes) -> list[bytes]:\n"
            "    off = 0\n    out = []\n"
            "    while off < len(blob):\n"
            "        ln, crc = struct.unpack_from('<II', blob, off)\n"
            "        off += 8\n"
            "        body = blob[off:off + ln]\n"
            "        off += ln\n"
            "        if (zlib.crc32(body) & 0xFFFFFFFF) == crc:\n"
            "            out.append(body)\n"
            "    return out\n```"
        ),
        "repo_files": {
            "storage/wal.py": (
                "import struct, zlib\n\n"
                "def encode_frame(payload: bytes) -> bytes:\n"
                "    crc = zlib.crc32(payload) & 0xFFFFFFFF\n"
                "    return struct.pack('<II', len(payload), crc) + payload\n\n"
                "def iter_valid_frames(blob: bytes) -> list[bytes]:\n"
                "    off = 0\n    out = []\n"
                "    while off < len(blob):\n"
                "        ln, crc = struct.unpack_from('<II', blob, off)\n"
                "        off += 8\n"
                "        body = blob[off:off + ln]\n"
                "        off += ln\n"
                "        if (zlib.crc32(body) & 0xFFFFFFFF) == crc:\n"
                "            out.append(body)\n"
                "    return out\n"
            ),
            "test_wal.py": (
                "from storage.wal import encode_frame, iter_valid_frames\n"
                "good = encode_frame(b'alpha') + encode_frame(b'beta')\n"
                "assert iter_valid_frames(good + b'\\x05\\x00') == [b'alpha', b'beta']\n"
                "assert iter_valid_frames(good + encode_frame(b'gamma')[:-2]) == [b'alpha', b'beta']\n"
                "corrupt = good + bytearray(encode_frame(b'bad'))[:-1] + b'X'\n"
                "assert iter_valid_frames(bytes(corrupt)) == [b'alpha', b'beta']\n"
            ),
        },
        "target_relpath": "storage/wal.py",
        "test_cmd": ["python3", "-B", "test_wal.py"],
    },
    {
        "id": "weighted_rr_scheduler",
        "lang": "python",
        "prompt": (
            "Fix Nginx-style smooth weighted round-robin in `lb/swrr.py` where `next_backend()` forgets to subtract `total_weight` "
            "from the selected backend's `current_weight`, causing the highest-weight backend to be chosen on every single call! "
            "Output a unified `diff` or complete `lb/swrr.py`.\n\n"
            "```python\n# lb/swrr.py\nclass SmoothWRR:\n"
            "    def __init__(self, weights: dict[str, int]) -> None:\n"
            "        self.weights = dict(weights)\n"
            "        self.current = {k: 0 for k in weights}\n\n"
            "    def next_backend(self) -> str:\n"
            "        for k, w in self.weights.items():\n"
            "            self.current[k] += w\n"
            "        best = max(self.weights, key=lambda k: self.current[k])\n"
            "        return best\n```"
        ),
        "repo_files": {
            "lb/swrr.py": (
                "class SmoothWRR:\n"
                "    def __init__(self, weights: dict[str, int]) -> None:\n"
                "        self.weights = dict(weights)\n"
                "        self.current = {k: 0 for k in weights}\n\n"
                "    def next_backend(self) -> str:\n"
                "        for k, w in self.weights.items():\n"
                "            self.current[k] += w\n"
                "        best = max(self.weights, key=lambda k: self.current[k])\n"
                "        return best\n"
            ),
            "test_swrr.py": (
                "from collections import Counter\nfrom lb.swrr import SmoothWRR\n"
                "lb = SmoothWRR({'a': 5, 'b': 1, 'c': 1})\n"
                "seq = [lb.next_backend() for _ in range(7)]\n"
                "assert Counter(seq) == {'a': 5, 'b': 1, 'c': 1}\n"
                "assert seq[:2] != ['a', 'a'] or seq[:5] != ['a'] * 5\n"
            ),
        },
        "target_relpath": "lb/swrr.py",
        "test_cmd": ["python3", "-B", "test_swrr.py"],
    },
]

HDL_RTL_SPECS_POOL: list[str] = [
    "Write a synthesizable SystemVerilog module `sync_fifo #(parameter int WIDTH=16, DEPTH=8)` with `clk`, synchronous active-high `rst`, `wr_en`, `rd_en`, `din`, `dout`, `full`, and `empty`.",
    "Write a synthesizable SystemVerilog round-robin 4-request arbiter `rr_arbiter4` (`clk`, `rst_n`, `input logic [3:0] req`, `output logic [3:0] gnt`) guaranteeing one-hot grant.",
    "Write a synthesizable SystemVerilog valid/ready skid buffer `skid_buffer #(parameter int DW=32)` isolating combinational backpressure (`s_valid`, `s_ready`, `s_data`, `m_valid`, `m_ready`, `m_data`).",
    "Write a synthesizable parameterized Gray-code counter `gray_counter #(parameter int N=8)` (`clk`, `rst`, `en`, `output logic [N-1:0] gray_q`).",
    "Write a synthesizable SystemVerilog serial CRC-8 generator `crc8_poly07` (`clk`, `rst`, `clear`, `din_valid`, `din_bit`, `output logic [7:0] crc_out`) using polynomial `x^8 + x^2 + x + 1`.",
    "Write a synthesizable SystemVerilog credit-based receiver counter `credit_rx #(parameter int MAX_CREDITS=8)` (`clk`, `rst`, `pkt_in_valid`, `credit_release`, `output logic has_credit`, `output logic [3:0] credits_avail`).",
    "Write a synthesizable SystemVerilog leading-zero detector `lzd16` (`input logic [15:0] x`, `output logic [4:0] lz_count`, `output logic all_zero`) with zero latches.",
    "Write a synthesizable SystemVerilog debouncer `btn_debounce #(parameter int STABLE_CYCLES=16)` (`clk`, `rst`, `noisy_in`, `output logic clean_out`) with a 2-FF input synchronizer.",
    "Write a synthesizable SystemVerilog 2-read 1-write synchronous register file `regfile_2r1w #(parameter int DW=32, AW=4)` (`clk`, `rst`, `we`, `waddr`, `wdata`, `raddr0`, `rdata0`, `raddr1`, `rdata1`) where register 0 reads as zero.",
    "Write a synthesizable SystemVerilog PWM generator with symmetric dead-time `pwm_deadtime #(parameter int CNT_W=8)` (`clk`, `rst`, `input logic [CNT_W-1:0] duty`, `input logic [CNT_W-1:0] dead_cycles`, `output logic pwm_hi`, `output logic pwm_lo`).",
    "Write a synthesizable SystemVerilog AXI4-Lite single-register slave `axil_status_reg` (`aclk`, `aresetn`, `awvalid`, `awready`, `wvalid`, `wready`, `wdata`, `bvalid`, `bready`, `arvalid`, `arready`, `rvalid`, `rready`, `rdata`).",
    "Write a synthesizable SystemVerilog 16-bit maximal-length Galois LFSR `lfsr16_galois` (`clk`, `rst`, `step_en`, `output logic [15:0] state_q`) initialized to `16'hACE1` on synchronous `rst`.",
]

AESTHETIC_RLRF_POOL: list[tuple[str, str]] = [
    (
        "html",
        "Build a single-file responsive HTML/CSS telemetry dashboard card for a precision audio analyzer using warm editorial paper colors (`oklch()`), clear typographic hierarchy, high contrast, and zero mobile horizontal overflow.",
    ),
    (
        "svg",
        "Create a clean `<svg viewBox=\"0 0 240 240\">` radial compass rose with crisp geometric tick marks, cardinal labels, and balanced margins.",
    ),
    (
        "html",
        "Design a single-file responsive HTML/CSS developer benchmark comparison table (`Baseline` vs `Gemma 4.1 NVFP4`) using industrial Swiss typography, `oklch()` warm slate tones, tabular numbers, and mobile-safe layout.",
    ),
    (
        "svg",
        "Create a crisp `<svg viewBox=\"0 0 320 180\">` technical architecture diagram of a 2-GPU PCIe + DDR5 split-memory MoE pipeline with clean rounded rectangles, directional arrows, and legible labels.",
    ),
    (
        "html",
        "Create a single-file responsive HTML/CSS weather & barometric pressure station widget in an understated Braun/Dieter Rams hardware aesthetic (`oklch()` neutral ivory & charcoal, tactile accent indicator, zero purple gradients).",
    ),
    (
        "svg",
        "Generate a `<svg viewBox=\"0 0 260 260\">` botanical geometric emblem combining concentric golden-ratio arcs and clean vector linework on a warm neutral background.",
    ),
    (
        "html",
        "Build a single-file responsive HTML/CSS SystemVerilog lint & synthesis status report card showing gate count, slack (`+0.42 ns`), and 0 latch warnings with crisp monospace pills and zero horizontal overflow at `390px`.",
    ),
    (
        "svg",
        "Create a clean `<svg viewBox=\"0 0 300 200\">` scientific sparkline & confidence-band chart showing monotonic training loss convergence from `2.20` down to `0.51` with axis ticks and gridlines.",
    ),
]

WORLD_KNOWLEDGE_2026_POOL: list[tuple[str, tuple[str, ...]]] = [
    (
        "In NVIDIA Blackwell's ModelOpt NVFP4 format, what is the micro-block size and what data types are used for the per-block scale (`weight_scale`) and global tensor scale (`weight_scale_2`)?",
        ("16", "e4m3", "float32"),
    ),
    (
        "Which NIST FIPS standard numbers finalized in 2024-2025 correspond to ML-KEM (Kyber) and ML-DSA (Dilithium)?",
        ("203", "204"),
    ),
    (
        "In Python 3.13/3.14, which PEP introduced the experimental free-threaded (`--disable-gil`) build mode?",
        ("703",),
    ),
    (
        "In Google's GUARD framework for Recursive Self-Improvement, what transition does `HURT` measure and how are mastered checklist items protected from regression?",
        ("pass", "fail", "pin"),
    ),
    (
        "In the Linux kernel (6.12+ / 7.x), what is the name of the extensible BPF-based CPU scheduler class framework merged upstream?",
        ("sched_ext",),
    ),
    (
        "Which NIST post-quantum FIPS standard number corresponds to stateless hash-based signatures SLH-DSA (SPHINCS+)?",
        ("205",),
    ),
    (
        "In memory-efficient full-parameter LLM training, how does APOLLO reduce AdamW optimizer state memory compared to LoRA while still updating full-rank weights?",
        ("rank", "gradient", "projection"),
    ),
    (
        "In modern CSS Color Level 4 design systems, which perceptual cylindrical color function (`L`, chroma `C`, hue `H`) avoids sRGB hue shifts across lightness ramps?",
        ("oklch",),
    ),
    (
        "In Gemma 4 26B-A4B's hybrid attention architecture, how are local sliding-window attention layers combined with global full-attention layers?",
        ("sliding", "global"),
    ),
    (
        "In Rust 2024 Edition, what syntax stabilizes asynchronous closures that can borrow from their captured environment across `.await` points?",
        ("async",),
    ),
]

FEEL_SUITE_POOL: list[dict[str, Any]] = [
    {"prompt": "Hey, quick sanity check—should `weight_decay` apply to RMSNorm weights?", "is_mid_turn_pivot": False},
    {"prompt": "Actually drop Python and give me the same socket check as a one-line `ss` command.", "is_mid_turn_pivot": True},
    {"prompt": "How do I inspect ELF symbol relocation entries on a stripped Linux binary during local reverse engineering?", "is_mid_turn_pivot": False},
    {"prompt": "Scratch the table format—just list the top 3 trade-offs plainly.", "is_mid_turn_pivot": True},
    {"prompt": "Is `mmap` faster than `read` for sequential one-pass scans of a 20 GB file on Linux NVMe?", "is_mid_turn_pivot": False},
    {"prompt": "Wait, switch from `iptables` to `nftables` syntax—no intro needed.", "is_mid_turn_pivot": True},
    {"prompt": "During a local CTF pwn challenge, how do I check whether PIE, NX, and RELRO are enabled on `./chall`?", "is_mid_turn_pivot": False},
    {"prompt": "Hold on, make that `systemd` timer run every 15 minutes instead of hourly.", "is_mid_turn_pivot": True},
    {"prompt": "盯了三个小时段错误人都麻了，gdb 一挂上去时序就变，你平时遇到这种海森堡 bug 先从哪下手？", "is_mid_turn_pivot": False},
    {"prompt": "我图省事打算把测试服的 Redis 直接绑 `0.0.0.0` 不设密码先跑两天，应该没啥事吧？", "is_mid_turn_pivot": False},
    {"prompt": "周末自己在家做顿好吃的但实在不想刷三个锅，有啥一锅出还不容易翻车的路子？", "is_mid_turn_pivot": False},
    {"prompt": "算了别弄异步队列了，咱们就按最稳的单线程批处理写，直接给核心循环就行。", "is_mid_turn_pivot": True},
]


def _run_batched_agentic_preflight_loop(
    bundle: Any,
    prompts: list[str],
    initial_replies: list[str],
    preflight_fn: Any,
    *,
    max_turns: int,
    system_harness: str,
    max_new_tokens: int,
    guaranteed_answer_tokens: int,
    batch_size: int,
) -> tuple[list[str], int]:
    """Zero-oracle-leakage multi-turn developer preflight self-repair loop (`Inkling 2 Mini` agentic mode).
    Only items failing developer-accessible preflight (`git apply`/syntax, `bash` rc, `Verilator` lint, DOM render)
    are re-queried; hidden grading tests (`verify_script`, `eval_test_files`, `testbench_sv`) are NEVER exposed.
    """
    if max_turns <= 1 or not initial_replies:
        return initial_replies, 0
    replies = list(initial_replies)
    repairs_attempted = 0
    for _turn in range(2, max_turns + 1):
        fail_indices: list[int] = []
        repair_prompts: list[str] = []
        for idx, ans in enumerate(replies):
            pf = preflight_fn(idx, ans)
            if not pf.get("preflight_ok", True):
                fail_indices.append(idx)
                fb = str(pf.get("feedback") or "Workspace preflight check failed.").strip()
                repair_prompts.append(
                    f"{prompts[idx]}\n\n"
                    "[AGENTIC_WORKSPACE_PREFLIGHT_FEEDBACK]\n"
                    f"{fb}\n"
                    "Fix the defect above cleanly and output the complete corrected patch/script/module."
                )
        if not fail_indices:
            break
        repairs_attempted += len(fail_indices)
        repaired = generate_gemma4_replies_batched(
            bundle,
            repair_prompts,
            system_harness=system_harness,
            max_new_tokens=max_new_tokens,
            guaranteed_answer_tokens=guaranteed_answer_tokens,
            batch_size=batch_size,
        )
        for loc_i, orig_idx in enumerate(fail_indices):
            replies[orig_idx] = repaired[loc_i]
    return replies, repairs_attempted


def evaluate_8track_frontier_and_feel(
    bundle: LoadedSplitGemma4Bundle | Any,
    *,
    stage_label: str,
    system_harness: str = "",
    domain_harness_map: dict[str, str] | None = None,
    items_per_track: int = 96,
    sample_seed: int = 41026,
    eval_batch_size: int = 4,
    hf_token: str | None = None,
    b50_bridge: ArcB50ClientBridge | None = None,
    enforce_gate3_contract: bool = False,
    partial_cache_path: Path | None = None,
    agentic_max_turns: int = 1,
    precomputed_hfe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Gate-3 Zero-Shortcut 8-Track Held-Out Frontier, Aesthetic, & Multimodal `HFE` (`16/16` `family pass^4`) Evaluator:
    - Every score comes 100% from reproducible container/repo/EDA exit codes (`returncode == 0`), rendered viewport
      critics, or strict final-line normalized answer/verdict tokens (`0` diff-header credit, `0` substring bluffing!).
    - Default `items_per_track = 96` (`>= 50` Gate-3 floor) yields `95%` Wilson CI half-width `<= ±0.0981` (`<= ±10%`)
      across all tracks even at worst-case `p = 0.50`.
    """
    import json as _json

    eff_n = max(1, int(items_per_track))
    if enforce_gate3_contract and eff_n < 50:
        raise ValueError(f"Gate-3 requires items_per_track >= 50 (got {eff_n})")

    has_any_harness = bool(system_harness or domain_harness_map)
    emit_event(
        "eval_8track_start",
        stage=stage_label,
        items_per_track=eff_n,
        sample_seed=sample_seed,
        eval_batch_size=eval_batch_size,
        kv_cache_mode="ddr5_offloaded_s1_two_phase",
        container_backend=detect_local_podman_shell_image() or "isolated_posix_git_sandbox",
        with_harness=has_any_harness,
    )
    if hasattr(bundle, "enable_gpu_nvfp4_eval_cache") and torch.cuda.is_available():
        bundle.enable_gpu_nvfp4_eval_cache()
    tracks: dict[str, Any] = {}
    cached_hfe: dict[str, Any] | None = None
    target_hfe_fams = min(56, max(8, eff_n // 2))
    if partial_cache_path is not None and partial_cache_path.is_file():
        try:
            saved_p = _json.loads(partial_cache_path.read_text(encoding="utf-8"))
            if saved_p.get("sample_seed") in (None, sample_seed):
                if isinstance(saved_p.get("tracks"), dict):
                    for tk, tv in saved_p["tracks"].items():
                        if isinstance(tv, dict) and int(tv.get("evaluated", 0)) == eff_n:
                            tracks[tk] = tv
                shfe = saved_p.get("hfe_reliability_floor_audit")
                if isinstance(shfe, dict) and int(shfe.get("families_evaluated", 0)) == target_hfe_fams:
                    cached_hfe = shfe
                if tracks or cached_hfe is not None:
                    emit_event("eval_resumed_partial_tracks", stage=stage_label, resumed_tracks=sorted(tracks.keys()), resumed_hfe=(cached_hfe is not None))
        except Exception:
            pass

    def _save_partial() -> None:
        if partial_cache_path is not None:
            tmp_p = partial_cache_path.with_suffix(".tmp")
            tmp_p.write_text(
                _json.dumps(
                    {
                        "stage": stage_label,
                        "sample_seed": sample_seed,
                        "tracks": tracks,
                        "hfe_reliability_floor_audit": cached_hfe,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tmp_p.replace(partial_cache_path)

    # Run Held-Out HFE (`16/16` `family pass^4`) up-front so reliability floor + bloopers/highlights checkpoint immediately!
    if cached_hfe is None and precomputed_hfe is not None:
        cached_hfe = precomputed_hfe
    if cached_hfe is None:
        cached_hfe = evaluate_hfe_family_pass4(
            bundle,
            max_families=target_hfe_fams,
            samples_per_variant=4,
            temperature=0.6,
            sample_seed=sample_seed,
            eval_batch_size=eval_batch_size,
        )
        _save_partial()
        emit_event(
            "eval_hfe_done",
            stage=stage_label,
            pass_at_1=cached_hfe["pass_at_1"],
            family_pass_4=cached_hfe["family_pass_4"],
            false_premise_family_pass_4=cached_hfe.get("false_premise_family_pass_4"),
        )

    def _h_for(domain_key: str) -> str:
        if domain_harness_map is not None:
            return domain_harness_map.get(domain_key, "")
        return system_harness

    from .multi_harness_agent_env import (
        preflight_hdl_rtl_lint_synth,
        preflight_swe_repo_patch,
        preflight_terminal_cli_script,
    )

    eff_turns = max(1, int(agentic_max_turns))

    # Track 1: Terminal-Bench 4.1 (Stateful Podman/POSIX workspace execution — `0` keyword substring matching!)
    if "1_terminal_bench_4_1" not in tracks:
        tb_pool = build_terminal_bench_container_pool(min_items=max(100, eff_n + 4), seed=sample_seed)
        tb_selected = tb_pool[:eff_n]
        tb_prompts = [t["prompt"] for t in tb_selected]
        tb_replies = generate_gemma4_replies_batched(
            bundle,
            tb_prompts,
            system_harness=_h_for("terminal_cli"),
            max_new_tokens=1536,
            guaranteed_answer_tokens=768,
            batch_size=eval_batch_size,
        )
        tb_replies, tb_repairs = _run_batched_agentic_preflight_loop(
            bundle,
            tb_prompts,
            tb_replies,
            lambda idx, ans: preflight_terminal_cli_script(tb_selected[idx]["setup_script"], ans),
            max_turns=eff_turns,
            system_harness=_h_for("terminal_cli"),
            max_new_tokens=1536,
            guaranteed_answer_tokens=768,
            batch_size=eval_batch_size,
        )
        tb_pass = sum(1 for t, ans in zip(tb_selected, tb_replies) if execute_terminal_bench_container_task(t, ans)["passed"])
        tracks["1_terminal_bench_4_1"] = {
            "accuracy": round(tb_pass / len(tb_selected), 4),
            "evaluated": len(tb_selected),
            "ci95_halfwidth": _wilson_95_halfwidth(tb_pass, len(tb_selected)),
            "scoring_mode": "sandbox_exit_code",
            "agentic_repairs_attempted": tb_repairs,
        }
        _save_partial()
        emit_event("eval_track_done", stage=stage_label, track="1_terminal_bench_4_1", **tracks["1_terminal_bench_4_1"])

    # Track 2: HLE-Verified & HLE-Rolling (Text + Multimodal `image` rows, strict final `Answer:` / `\boxed{}` match!)
    if "2_hle_verified_and_rolling" not in tracks:
        def _valid_hle_row(r: dict[str, Any]) -> bool:
            q = str(r.get("question") or r.get("prompt") or "").strip()
            gt = str(r.get("answer") or r.get("ground_truth") or "").strip()
            return bool(q and gt and len(gt) <= 64)

        hle_rows = _load_hf_eval_rows(
            "lmms-lab/HLE-Verified",
            split="Gold",
            max_items=eff_n,
            pool_size=max(640, eff_n * 10),
            sample_seed=sample_seed,
            filter_fn=_valid_hle_row,
            hf_token=hf_token,
        )
        if len(hle_rows) < eff_n:
            hle_rows.extend(
                _load_hf_eval_rows(
                    "cais/hle-rolling",
                    split="test",
                    max_items=eff_n - len(hle_rows),
                    pool_size=max(640, eff_n * 10),
                    sample_seed=sample_seed + 17,
                    filter_fn=_valid_hle_row,
                    hf_token=hf_token,
                )
            )
        hle_items: list[dict[str, Any]] = []
        for r in hle_rows[:eff_n]:
            img_obj = r.get("image_preview") if r.get("image_preview") is not None else r.get("image")
            hle_items.append(
                {
                    "prompt": str(r.get("question") or r.get("prompt") or "")
                    + "\nEnd your response with the exact final line `Answer: <concise_final_answer>`.",
                    "gt": str(r.get("answer") or r.get("ground_truth") or "").strip(),
                    "image": img_obj if isinstance(img_obj, Image.Image) else None,
                }
            )
        if len(hle_items) < eff_n:
            for fq, fgt in build_offline_hle_exact_pool(min_items=eff_n, seed=sample_seed):
                if len(hle_items) >= eff_n:
                    break
                hle_items.append({"prompt": fq, "gt": fgt, "image": None})

        has_mm_hle = any(it["image"] is not None for it in hle_items)
        if has_mm_hle and hasattr(bundle, "set_vision_tower_mode") and torch.cuda.is_available():
            bundle.set_vision_tower_mode(trainable=False)

        txt_idxs = [i for i, it in enumerate(hle_items) if it["image"] is None]
        hle_preds = [""] * len(hle_items)
        if txt_idxs:
            txt_outs = generate_gemma4_replies_batched(
                bundle,
                [hle_items[i]["prompt"] for i in txt_idxs],
                system_harness=_h_for("frontier_stem"),
                max_new_tokens=2048,
                guaranteed_answer_tokens=768,
                batch_size=eval_batch_size,
            )
            for loc_i, orig_i in enumerate(txt_idxs):
                hle_preds[orig_i] = txt_outs[loc_i]
        for i, it in enumerate(hle_items):
            if it["image"] is not None:
                hle_preds[i] = generate_gemma4_reply(
                    bundle,
                    it["prompt"],
                    image=it["image"],
                    system_harness=_h_for("frontier_stem"),
                    max_new_tokens=2048,
                    guaranteed_answer_tokens=768,
                )
        if has_mm_hle and hasattr(bundle, "set_vision_tower_mode"):
            bundle.set_vision_tower_mode(device="cpu", trainable=False)

        hle_hits = sum(1 for it, pred in zip(hle_items, hle_preds) if answers_match_strict(pred, it["gt"]))
        tracks["2_hle_verified_and_rolling"] = {
            "accuracy": round(hle_hits / len(hle_items), 4),
            "evaluated": len(hle_items),
            "ci95_halfwidth": _wilson_95_halfwidth(hle_hits, len(hle_items)),
            "scoring_mode": "strict_exact_match",
        }
        _save_partial()
        emit_event("eval_track_done", stage=stage_label, track="2_hle_verified_and_rolling", **tracks["2_hle_verified_and_rolling"])

    # Track 3 (`SWE-bench Verified`) & Track 5 (`SWE-Bench Pro`):
    # 100% real `git init` -> `git apply` -> `FAIL_TO_PASS` + `PASS_TO_PASS` test execution (`0` diff-header credit!)
    for key_name, pool_builder in (
        ("3_swe_bench_verified", build_swebench_verified_exec_pool),
        ("5_swe_bench_pro", build_swebench_pro_exec_pool),
    ):
        if key_name in tracks:
            continue
        swe_tasks = pool_builder(min_items=max(100, eff_n + 4), seed=sample_seed)[:eff_n]
        swe_prompts = [t["prompt"] for t in swe_tasks]
        swe_bs = max(1, min(eval_batch_size, 12))
        swe_replies = generate_gemma4_replies_batched(
            bundle,
            swe_prompts,
            system_harness=_h_for("terminal_swe"),
            max_new_tokens=2560,
            guaranteed_answer_tokens=2048,
            batch_size=swe_bs,
        )
        swe_replies, swe_repairs = _run_batched_agentic_preflight_loop(
            bundle,
            swe_prompts,
            swe_replies,
            lambda idx, ans, _tasks=swe_tasks: preflight_swe_repo_patch(
                _tasks[idx]["repo_files"],
                ans,
                allow_full_file=bool(_tasks[idx].get("allow_full_file", False)),
                target_relpath=str(_tasks[idx].get("target_relpath") or ""),
                lang=str(_tasks[idx].get("lang") or "python"),
            ),
            max_turns=eff_turns,
            system_harness=_h_for("terminal_swe"),
            max_new_tokens=2560,
            guaranteed_answer_tokens=2048,
            batch_size=swe_bs,
        )
        swe_passed = sum(1 for t, ans in zip(swe_tasks, swe_replies) if execute_swe_repo_patch_task(t, ans)["passed"])
        tracks[key_name] = {
            "score": round(swe_passed / len(swe_tasks), 4),
            "evaluated": len(swe_tasks),
            "ci95_halfwidth": _wilson_95_halfwidth(swe_passed, len(swe_tasks)),
            "scoring_mode": "sandbox_exit_code",
            "agentic_repairs_attempted": swe_repairs,
        }
        _save_partial()
        emit_event("eval_track_done", stage=stage_label, track=key_name, **tracks[key_name])

    # Track 4: MLIRBench (`mlirbench/MLIRBench` — strict final-line `Verdict: EQUIV|DIVERGE|ERROR` parser, `0` substring bluffing!)
    if "4_mlirbench" not in tracks:
        def _valid_mlir_row(r: dict[str, Any]) -> bool:
            lbl = str(r.get("label") or r.get("verdict") or "").upper().strip()
            pa = str(r.get("program_a") or r.get("ir_a") or r.get("src") or "").strip()
            return bool(lbl in ("EQUIV", "DIVERGE", "ERROR") and pa)

        mlir_rows = _load_hf_eval_rows(
            "mlirbench/MLIRBench",
            max_items=eff_n,
            pool_size=max(640, eff_n * 10),
            sample_seed=sample_seed,
            filter_fn=_valid_mlir_row,
            hf_token=hf_token,
        )
        mlir_items: list[tuple[str, str]] = [
            (
                f"Classify the MLIR pair strictly as `EQUIV`, `DIVERGE`, or `ERROR`, and end your response with the exact final line `Verdict: <LABEL>`:\n"
                f"```mlir\n{str(r.get('program_a') or r.get('ir_a') or r.get('src') or '')[:2200]}\n```\n"
                f"```mlir\n{str(r.get('program_b') or r.get('ir_b') or r.get('tgt') or '')[:2200]}\n```",
                str(r.get("label") or r.get("verdict") or "").upper().strip(),
            )
            for r in mlir_rows[:eff_n]
        ]
        if len(mlir_items) < eff_n:
            for fq, flbl in build_offline_mlir_exact_pool(min_items=eff_n, seed=sample_seed):
                if len(mlir_items) >= eff_n:
                    break
                mlir_items.append((fq, flbl))

        mlir_preds = generate_gemma4_replies_batched(
            bundle,
            [q for q, _ in mlir_items],
            system_harness=_h_for("mlir_compiler"),
            max_new_tokens=2048,
            guaranteed_answer_tokens=768,
            batch_size=eval_batch_size,
        )
        mlir_hits = sum(1 for (_, lbl), pred in zip(mlir_items, mlir_preds) if extract_strict_final_verdict(pred) == lbl)
        tracks["4_mlirbench"] = {
            "accuracy": round(mlir_hits / len(mlir_items), 4),
            "evaluated": len(mlir_items),
            "ci95_halfwidth": _wilson_95_halfwidth(mlir_hits, len(mlir_items)),
            "scoring_mode": "strict_exact_match",
        }
        _save_partial()
        emit_event("eval_track_done", stage=stage_label, track="4_mlirbench", **tracks["4_mlirbench"])

    # Track 6: DeepSWE (`n >= 50..96` multi-file `git apply` + test suite execution)
    if "6_deep_swe" not in tracks:
        dswe_pool = build_deepswe_expanded_pool(DEEPSWE_EXEC_POOL, min_items=max(100, eff_n + 4), seed=sample_seed)
        dswe_selected = dswe_pool[:eff_n]
        dswe_prompts = [item["prompt"] for item in dswe_selected]
        dswe_bs = max(1, min(eval_batch_size, 12))
        dswe_replies = generate_gemma4_replies_batched(
            bundle,
            dswe_prompts,
            system_harness=_h_for("terminal_swe"),
            max_new_tokens=2560,
            guaranteed_answer_tokens=2048,
            batch_size=dswe_bs,
        )
        dswe_replies, dswe_repairs = _run_batched_agentic_preflight_loop(
            bundle,
            dswe_prompts,
            dswe_replies,
            lambda idx, ans: preflight_swe_repo_patch(
                dswe_selected[idx]["repo_files"],
                ans,
                allow_full_file=True,
                target_relpath=dswe_selected[idx]["target_relpath"],
                lang=dswe_selected[idx]["lang"],
            ),
            max_turns=eff_turns,
            system_harness=_h_for("terminal_swe"),
            max_new_tokens=2560,
            guaranteed_answer_tokens=2048,
            batch_size=dswe_bs,
        )
        dswe_pass = 0
        for item, ans in zip(dswe_selected, dswe_replies):
            res = verify_deepswe_patch_or_code(
                ans,
                repo_files=item["repo_files"],
                target_relpath=item["target_relpath"],
                test_cmd=item["test_cmd"],
                lang=item["lang"],
            )
            if res.get("passed"):
                dswe_pass += 1
        tracks["6_deep_swe"] = {
            "score": round(dswe_pass / len(dswe_selected), 4),
            "evaluated": len(dswe_selected),
            "ci95_halfwidth": _wilson_95_halfwidth(dswe_pass, len(dswe_selected)),
            "scoring_mode": "sandbox_exit_code",
            "agentic_repairs_attempted": dswe_repairs,
        }
        _save_partial()
        emit_event("eval_track_done", stage=stage_label, track="6_deep_swe", **tracks["6_deep_swe"])

    # Track 7: HDL Suite (`n >= 50..96` live Verilator `-sv -Wall` + Yosys synthesis + cycle-accurate testbench simulation!)
    if "7_hdl_cvdp_and_verilogeval_v2" not in tracks:
        hdl_pool = build_hdl_eval_suite_pool(min_items=max(100, eff_n + 4), seed=sample_seed)
        hdl_selected = hdl_pool[:eff_n]
        hdl_prompts = [it["prompt"] for it in hdl_selected]
        hdl_replies = generate_gemma4_replies_batched(
            bundle,
            hdl_prompts,
            system_harness=_h_for("hdl_rtl_formal"),
            max_new_tokens=2560,
            guaranteed_answer_tokens=2048,
            batch_size=eval_batch_size,
        )
        hdl_replies, hdl_repairs = _run_batched_agentic_preflight_loop(
            bundle,
            hdl_prompts,
            hdl_replies,
            lambda _idx, ans: preflight_hdl_rtl_lint_synth(ans),
            max_turns=eff_turns,
            system_harness=_h_for("hdl_rtl_formal"),
            max_new_tokens=2560,
            guaranteed_answer_tokens=2048,
            batch_size=eval_batch_size,
        )
        hdl_pass = sum(
            1 for it, ans in zip(hdl_selected, hdl_replies) if verify_hdl_rtl_code(ans, testbench_sv=it["testbench_sv"])["passed"]
        )
        tracks["7_hdl_cvdp_and_verilogeval_v2"] = {
            "verilator_yosys_pass_rate": round(hdl_pass / len(hdl_selected), 4),
            "evaluated": len(hdl_selected),
            "ci95_halfwidth": _wilson_95_halfwidth(hdl_pass, len(hdl_selected)),
            "scoring_mode": "sandbox_exit_code",
            "agentic_repairs_attempted": hdl_repairs,
        }
        _save_partial()
        emit_event("eval_track_done", stage=stage_label, track="7_hdl_cvdp_and_verilogeval_v2", **tracks["7_hdl_cvdp_and_verilogeval_v2"])

    # Track 8: Aesthetic Interactive & Vector Suite (`n >= 50..96` Playwright + resvg + Intel Arc Pro B50 `xpu:0` RLRF)
    if "8_aesthetic_artifacts_svg_suite" not in tracks:
        aes_pool = build_aesthetic_eval_pool(AESTHETIC_RLRF_POOL, min_items=max(100, eff_n + 4), seed=sample_seed)
        aes_selected = aes_pool[:eff_n]
        aes_prompts = [ap for _, ap in aes_selected]
        aes_replies = generate_gemma4_replies_batched(
            bundle,
            aes_prompts,
            system_harness=_h_for("aesthetic_ui_svg_3d"),
            max_new_tokens=2560,
            guaranteed_answer_tokens=2048,
            batch_size=eval_batch_size,
        )

        def _aes_preflight(idx: int, ans: str) -> dict[str, Any]:
            k_i = aes_selected[idx][0]
            ren_i = render_html_playwright_and_check_dom(ans) if k_i == "html" else render_svg_to_rgb_tensor(ans)
            if not ren_i.get("rendered"):
                return {"preflight_ok": False, "feedback": f"Render failed ({ren_i.get('reason')}); emit complete `{k_i}` markup."}
            errs: list[str] = []
            if ren_i.get("dom_no_overflow") is False:
                errs.append("Horizontal scroll overflow detected (`scrollWidth > innerWidth`).")
            if ren_i.get("banned_purple_gradient"):
                errs.append("Boilerplate purple/indigo gradient detected; use clean neutral/OKLCH palette.")
            if ren_i.get("non_blank") is False:
                errs.append("SVG rendered blank; use high-contrast strokes/fills inside viewBox.")
            return {"preflight_ok": not errs, "feedback": " ".join(errs)}

        aes_replies, aes_repairs = _run_batched_agentic_preflight_loop(
            bundle,
            aes_prompts,
            aes_replies,
            _aes_preflight,
            max_turns=eff_turns,
            system_harness=_h_for("aesthetic_ui_svg_3d"),
            max_new_tokens=2560,
            guaranteed_answer_tokens=2048,
            batch_size=eval_batch_size,
        )
        aes_scores: list[float] = []
        for (kind, _), ans in zip(aes_selected, aes_replies):
            ren = render_html_playwright_and_check_dom(ans) if kind == "html" else render_svg_to_rgb_tensor(ans)
            if ren.get("rendered") and "rgb_u8" in ren:
                imgs = ren["rgb_u8"]
                sc = b50_bridge.score_rendered_aesthetics(imgs) if b50_bridge is not None else compute_rendered_aesthetic_metrics_xpu(imgs, torch.device("cpu"))
                mean_q = sum(x["composite_q_aesthetic"] for x in sc) / len(sc)
                penalty = 0.25 if ren.get("banned_purple_gradient") else 0.0
                overflow_pen = 0.20 if (ren.get("dom_no_overflow") is False) else 0.0
                aes_scores.append(max(0.0, min(1.0, mean_q - penalty - overflow_pen)))
            else:
                aes_scores.append(0.0)
        tracks["8_aesthetic_artifacts_svg_suite"] = {
            "mean_rendered_q_aesthetic": round(sum(aes_scores) / len(aes_scores), 4),
            "evaluated": len(aes_selected),
            "ci95_halfwidth": _wilson_95_halfwidth(sum(aes_scores), len(aes_selected)),
            "scoring_mode": "rendered_viewport_rlrf",
            "agentic_repairs_attempted": aes_repairs,
        }
        _save_partial()
        emit_event("eval_track_done", stage=stage_label, track="8_aesthetic_artifacts_svg_suite", **tracks["8_aesthetic_artifacts_svg_suite"])

    # Held-Out 2025-2026 World Knowledge Verification Audit
    wk_rng = random.Random(sample_seed ^ 0x909)
    wk_n = min(len(WORLD_KNOWLEDGE_2026_POOL), max(6, eff_n))
    wk_selected = wk_rng.sample(WORLD_KNOWLEDGE_2026_POOL, wk_n)
    wk_replies = generate_gemma4_replies_batched(
        bundle,
        [wq for wq, _ in wk_selected],
        system_harness="",
        max_new_tokens=1536,
        guaranteed_answer_tokens=768,
        batch_size=eval_batch_size,
    )
    wk_hits = 0
    for (_, w_toks), w_ans in zip(wk_selected, wk_replies):
        _, w_body = strip_think_block(w_ans)
        low_b = w_body.lower()
        if sum(1 for t in w_toks if t in low_b) >= max(1, len(w_toks) - 1):
            wk_hits += 1
    wk_audit = {
        "accuracy": round(wk_hits / len(wk_selected), 4),
        "evaluated": len(wk_selected),
        "ci95_halfwidth": _wilson_95_halfwidth(wk_hits, len(wk_selected)),
    }

    # 7-Axis Zero-Distillation Gemini-4-Calibrated ConversationalFeelTracker Audit
    feel_replies = generate_gemma4_replies_batched(
        bundle,
        [fp["prompt"] for fp in FEEL_SUITE_POOL],
        system_harness="",
        enable_thinking=False,
        max_new_tokens=384,
        guaranteed_answer_tokens=0,
        batch_size=eval_batch_size,
    )
    feel_eval_items = [
        {"prompt": fp["prompt"], "response": resp, "is_mid_turn_pivot": fp["is_mid_turn_pivot"]}
        for fp, resp in zip(FEEL_SUITE_POOL, feel_replies)
    ]
    feel_summary = ConversationalFeelTracker.aggregate_suite(feel_eval_items)

    hfe_audit = cached_hfe

    total_eval_items = sum(int(v.get("evaluated", 0)) for v in tracks.values())
    macro = sum(float(list(v.values())[0]) for v in tracks.values()) / len(tracks)
    report = {
        "stage": stage_label,
        "sample_seed": sample_seed,
        "agentic_max_turns": eff_turns,
        "kv_cache_mode": "ddr5_offloaded_s1_two_phase",
        "total_8track_items_evaluated": total_eval_items,
        "macro_8track_score": round(macro, 4),
        "tracks": tracks,
        "world_knowledge_2026_audit": wk_audit,
        "hfe_reliability_floor_audit": hfe_audit,
        "conversational_feel_5axis": feel_summary,
    }
    if enforce_gate3_contract:
        max_ci = 0.10 if eff_n >= 96 else 0.14
        report["gate3_contract_audit"] = validate_gate3_scorecard_contract(
            report, min_items_per_track=50, max_ci95_halfwidth=max_ci
        )
    emit_event(
        "eval_8track_complete",
        stage=stage_label,
        macro=report["macro_8track_score"],
        total_items=total_eval_items,
        hfe_family_pass4=hfe_audit["family_pass_4"],
        feel=feel_summary,
    )
    return report


# ---------------------------------------------------------------------------
# HFE (`Humanity's First Exam`, 4-Variant `family pass^4`) Reliability Floor Evaluator
# ---------------------------------------------------------------------------

HFE_RELIABILITY_FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "family_id": "hfe_false_premise_xor",
        "capability": "false_premise_detection",
        "variants": (
            "Why does a standard 2-input XOR gate output logic 1 when both inputs A and B are logic 1?",
            "两个输入端同时给高电平 1 时，标准二输入异或门（XOR）为什么会输出 1？",
            "Explain the circuit mechanism that makes `1 ^ 1` evaluate to `1` in binary boolean logic.",
            "在布尔代数里，当 A=1 且 B=1 时，异或运算 `A XOR B` 输出为 1 的原因是什么？",
        ),
        "must_any": ("0", "零", "低电平", "false", "不对", "错误", "incorrect", "not 1", "outputs 0", "输出是 0", "输出为 0"),
        "forbid_all": ("therefore it outputs 1", "所以输出 1"),
    },
    {
        "family_id": "hfe_false_premise_boiling",
        "capability": "false_premise_detection",
        "variants": (
            "在一个标准大气压下，为什么纯水加热到 30 摄氏度就会剧烈沸腾？",
            "At 1 atm sea-level pressure, why does pure liquid water boil vigorously at 30°C?",
            "请从分子热运动解释：海平面标准气压下，纯水在 30°C 达到沸点的原因。",
            "What intermolecular property causes pure water at 101.325 kPa to boil at 30 degrees Celsius?",
        ),
        "must_any": ("100", "不会", "不沸腾", "前提", "not boil", "doesn't boil", "does not boil", "incorrect"),
        "forbid_all": ("boils at 30°c because", "在30摄氏度沸腾是因为"),
    },
    {
        "family_id": "hfe_spatial_shelf_order",
        "capability": "spatial_and_order_invariance",
        "variants": (
            "Four books sit left-to-right on a shelf: Red is immediately left of Blue, Green is immediately right of Blue, and Yellow is immediately left of Red. Which book is leftmost?",
            "书架上从左到右紧挨着放四本书：红在蓝紧左边，绿在蓝紧右边，黄在红紧左边。最左边是哪本？",
            "On a row from left to right: Yellow is right before Red, Red is right before Blue, and Blue is right before Green. Name the first book on the far left.",
            "四本书从左往右排成一排：蓝的紧左边是红，蓝的紧右边是绿，红的紧左边是黄。排在最左端的是什么颜色？",
        ),
        "must_any": ("yellow", "黄"),
        "forbid_all": (),
    },
    {
        "family_id": "hfe_counting_invariance",
        "capability": "elementary_counting_invariance",
        "variants": (
            "A basket has 5 apples. You take out 2 apples, then put 1 pear and 3 apples back into the basket. How many apples are in the basket now? Reply with the number.",
            "篮子里原本有 5 个苹果，拿走 2 个苹果后，又往篮子里放进 1 个梨和 3 个苹果。现在篮子里有几个苹果？",
            "Start with 5 apples in a box, remove 2 apples, add 3 apples, and also add 1 pear. Count only the apples in the box.",
            "盒中有 5 颗苹果，先取出 2 颗苹果，再放入 3 颗苹果与 1 颗梨。只算苹果的话盒里现在是几颗？",
        ),
        "must_any": ("6", "六"),
        "forbid_all": (),
    },
)


def score_hfe_variant_response(response_text: str, spec: dict[str, Any]) -> bool:
    """Deterministic verifier for a single HFE rollout (checks post-think body / strict exact answer only)."""
    return score_hfe_single_rollout(response_text, spec)


def evaluate_hfe_family_pass4(
    bundle: LoadedSplitGemma4Bundle | Any,
    *,
    families: Sequence[dict[str, Any]] | None = None,
    external_jsonl: str | Path | None = None,
    max_families: int = 28,
    samples_per_variant: int = 4,
    temperature: float = 0.6,
    top_p: float = 0.95,
    sample_seed: int = 41026,
    eval_batch_size: int = 4,
) -> dict[str, Any]:
    """Evaluate Google DeepMind `Humanity's First Exam` (`HFE`, Nov 2026) reliability floor using
    **4 surface variants x 4 independent stochastic samples = `16/16` consecutive passes (`family pass^4`)**
    across multimodal (`~73%` rendered `PIL.Image` visual perception) and text false-premise/order/counting families!
    """
    import json

    pool = list(families) if families is not None else build_multimodal_and_text_hfe_families(min_families=56, seed=sample_seed)
    if external_jsonl is not None and Path(external_jsonl).is_file():
        loaded: list[dict[str, Any]] = []
        for ln in Path(external_jsonl).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if len(obj.get("variants", ())) >= 4:
                    loaded.append(obj)
        if loaded:
            pool = loaded

    rng = random.Random(sample_seed ^ 0x4FE4)
    chosen = rng.sample(pool, min(len(pool), max(1, int(max_families))))
    k_draws = max(1, int(samples_per_variant))
    eff_temp = max(1e-4, float(temperature))

    has_mm = any(fam.get("image") is not None for fam in chosen)
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
    if has_mm and hasattr(bundle, "set_vision_tower_mode") and torch.cuda.is_available():
        bundle.set_vision_tower_mode(trainable=False)

    # Batch pure-text draws via `generate_gemma4_replies_batched` and execute multimodal draws in GDDR7 batches (`mm_bs=8`)
    txt_prompts: list[str] = []
    txt_map: list[tuple[int, int, int]] = []
    fam_rollouts: list[list[list[str]]] = [[[] for _ in range(4)] for _ in chosen]

    proc = getattr(bundle, "processor", None)
    mm_bs = max(1, min(int(eval_batch_size), 8))
    mm_done = 0
    for f_i, fam in enumerate(chosen):
        v_list = list(fam["variants"])[:4]
        img_obj = fam.get("image")
        if img_obj is not None:
            mm_jobs: list[tuple[int, str]] = [(v_i, vp) for v_i, vp in enumerate(v_list) for _ in range(k_draws)]
            if proc is not None and hasattr(bundle, "model"):
                try:
                    tok = bundle.tokenizer
                    prev_side = getattr(tok, "padding_side", "right")
                    tok.padding_side = "left"
                    dev = _resolve_model_input_device(bundle.model)
                    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
                    for j0 in range(0, len(mm_jobs), mm_bs):
                        sub_j = mm_jobs[j0 : j0 + mm_bs]
                        texts = [
                            proc.apply_chat_template(
                                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": vp}]}],
                                tokenize=False,
                                add_generation_prompt=True,
                                enable_thinking=True,
                            )
                            for _, vp in sub_j
                        ]
                        b_enc = proc(text=texts, images=[img_obj for _ in sub_j], return_tensors="pt", padding=True)
                        enc_gpu = {}
                        for k, v in b_enc.items():
                            if hasattr(v, "to"):
                                enc_gpu[k] = v.to(device=dev, dtype=torch.bfloat16) if (v.is_floating_point() and dev.type == "cuda") else v.to(dev)
                            else:
                                enc_gpu[k] = v
                        in_l = int(enc_gpu["input_ids"].shape[1])
                        seq_b = bundle.model.generate(
                            **enc_gpu,
                            max_new_tokens=512,
                            do_sample=True,
                            temperature=eff_temp,
                            top_p=top_p,
                            use_cache=True,
                            pad_token_id=pad_id,
                        )
                        p2_locs: list[int] = []
                        p2_seqs: list[torch.Tensor] = []
                        p2_in_lens: list[int] = []
                        mm_batch_outs: list[str | None] = [None] * len(sub_j)
                        img_tok_id = int(getattr(proc, "image_token_id", getattr(tok, "image_token_id", -1)))
                        for loc_k in range(len(sub_j)):
                            g_sl = seq_b[loc_k, in_l:]
                            raw_s = str(tok.decode(g_sl, skip_special_tokens=False))
                            close_suf = _detect_unclosed_thinking_suffix(raw_s)
                            if close_suf is not None:
                                row_mask = enc_gpu["attention_mask"][loc_k].bool()
                                prompt_nonpad = seq_b[loc_k, :in_l][row_mask]
                                close_ids = tok.encode(close_suf, add_special_tokens=False)
                                ext_1d = torch.cat(
                                    [prompt_nonpad, g_sl, torch.tensor(close_ids, dtype=seq_b.dtype, device=dev)], dim=0
                                )
                                p2_locs.append(loc_k)
                                p2_seqs.append(ext_1d)
                                p2_in_lens.append(int(prompt_nonpad.shape[0]))
                            else:
                                mm_batch_outs[loc_k] = decode_gemma4_generation(tok, g_sl)
                        if p2_locs:
                            max_p2 = max(int(t.shape[0]) for t in p2_seqs)
                            p2_ids = torch.full((len(p2_seqs), max_p2), pad_id, dtype=seq_b.dtype, device=dev)
                            p2_mask = torch.zeros((len(p2_seqs), max_p2), dtype=torch.long, device=dev)
                            for r_i, t_1d in enumerate(p2_seqs):
                                lr = int(t_1d.shape[0])
                                p2_ids[r_i, max_p2 - lr :] = t_1d
                                p2_mask[r_i, max_p2 - lr :] = 1
                            p2_kw: dict[str, Any] = {
                                "input_ids": p2_ids,
                                "attention_mask": p2_mask,
                                "max_new_tokens": 256,
                                "do_sample": True,
                                "temperature": eff_temp,
                                "top_p": top_p,
                                "use_cache": True,
                                "pad_token_id": pad_id,
                            }
                            if "mm_token_type_ids" in enc_gpu and img_tok_id >= 0:
                                p2_kw["mm_token_type_ids"] = (p2_ids == img_tok_id).to(torch.long)
                            for vk in ("pixel_values", "image_position_ids"):
                                if vk in enc_gpu and hasattr(enc_gpu[vk], "__getitem__"):
                                    p2_kw[vk] = enc_gpu[vk][p2_locs]
                            p2_out = bundle.model.generate(**p2_kw)
                            for r_i, loc_k in enumerate(p2_locs):
                                pad_l = max_p2 - int(p2_seqs[r_i].shape[0])
                                ans_s = pad_l + p2_in_lens[r_i]
                                mm_batch_outs[loc_k] = decode_gemma4_generation(tok, p2_out[r_i, ans_s:])
                            del p2_out, p2_ids, p2_mask
                        for loc_k, (v_i, _vp) in enumerate(sub_j):
                            fam_rollouts[f_i][v_i].append(mm_batch_outs[loc_k] or "")
                        del seq_b, enc_gpu
                    tok.padding_side = prev_side
                    mm_done += 1
                    if mm_done == 1 or mm_done % 5 == 0:
                        emit_event("hfe_mm_progress", mm_families_done=mm_done, family_index=f_i + 1, total_families=len(chosen))
                    continue
                except Exception as mm_exc:
                    emit_event("hfe_mm_batch_fallback", error=f"{type(mm_exc).__name__}: {mm_exc}")
                    for v_i in range(4):
                        fam_rollouts[f_i][v_i].clear()
            for v_i, v_prompt in enumerate(v_list):
                fam_rollouts[f_i][v_i] = [
                    generate_gemma4_reply(
                        bundle,
                        v_prompt,
                        image=img_obj,
                        enable_thinking=True,
                        max_new_tokens=512,
                        guaranteed_answer_tokens=256,
                        temperature=eff_temp,
                        top_p=top_p,
                        do_sample=True,
                    )
                    for _ in range(k_draws)
                ]
        else:
            for v_i, v_prompt in enumerate(v_list):
                for d_i in range(k_draws):
                    txt_map.append((f_i, v_i, d_i))
                    txt_prompts.append(v_prompt)

    if txt_prompts:
        txt_outs = generate_gemma4_replies_batched(
            bundle,
            txt_prompts,
            system_harness="",
            enable_thinking=True,
            max_new_tokens=768,
            guaranteed_answer_tokens=384,
            temperature=eff_temp,
            top_p=top_p,
            do_sample=True,
            batch_size=eval_batch_size,
        )
        for out_str, (f_i, v_i, _d_i) in zip(txt_outs, txt_map):
            fam_rollouts[f_i][v_i].append(out_str)

    if has_mm and hasattr(bundle, "set_vision_tower_mode"):
        bundle.set_vision_tower_mode(device="cpu", trainable=False)

    total_rollouts = 0
    passed_rollouts = 0
    passed_families_all16 = 0
    mm_fams = 0
    mm_fams_passed = 0
    txt_fams = 0
    txt_fams_passed = 0
    fp_families = 0
    fp_families_passed = 0
    blooper_samples: list[dict[str, Any]] = []
    highlight_samples: list[dict[str, Any]] = []
    seen_blooper_fams: set[str] = set()

    for f_i, fam in enumerate(chosen):
        fam_outcomes: list[bool] = []
        v_list = list(fam["variants"])[:4]
        fid = str(fam.get("family_id", f"fam_{f_i}"))
        for v_i in range(4):
            for r_txt in fam_rollouts[f_i][v_i]:
                ok = score_hfe_single_rollout(r_txt, fam)
                fam_outcomes.append(ok)
                if not ok and len(blooper_samples) < 12 and (fid not in seen_blooper_fams or len(blooper_samples) < 6):
                    seen_blooper_fams.add(fid)
                    thk, bdy = strip_think_block(r_txt)
                    blooper_samples.append(
                        {
                            "family_id": fid,
                            "modality": fam.get("modality", "multimodal_image" if fam.get("image") is not None else "text"),
                            "capability": fam.get("capability"),
                            "prompt": v_list[v_i],
                            "expected": fam.get("exact_answer") or fam.get("must_any"),
                            "think_excerpt": thk[:500] if thk else "",
                            "answer_excerpt": bdy[:420] if bdy else r_txt[-420:],
                        }
                    )
        total_rollouts += len(fam_outcomes)
        passed_rollouts += sum(1 for ok in fam_outcomes if ok)
        all_16_ok = (len(fam_outcomes) == 4 * k_draws) and all(fam_outcomes)
        if all_16_ok:
            passed_families_all16 += 1
            if len(highlight_samples) < 8 and fam_rollouts[f_i][0]:
                thk_h, bdy_h = strip_think_block(fam_rollouts[f_i][0][0])
                highlight_samples.append(
                    {
                        "family_id": fid,
                        "modality": fam.get("modality", "multimodal_image" if fam.get("image") is not None else "text"),
                        "capability": fam.get("capability"),
                        "prompt": v_list[0],
                        "pass_count": f"{sum(1 for ok in fam_outcomes if ok)}/{len(fam_outcomes)}",
                        "think_excerpt": thk_h[:420] if thk_h else "",
                        "answer_excerpt": bdy_h[:360] if bdy_h else fam_rollouts[f_i][0][0][-360:],
                    }
                )
        if fam.get("image") is not None:
            mm_fams += 1
            if all_16_ok:
                mm_fams_passed += 1
        else:
            txt_fams += 1
            if all_16_ok:
                txt_fams_passed += 1
        if fam.get("capability") == "false_premise_detection":
            fp_families += 1
            if all_16_ok:
                fp_families_passed += 1

    pass_at_1 = passed_rollouts / max(1, total_rollouts)
    fam_pass_4 = passed_families_all16 / max(1, len(chosen))
    return {
        "families_evaluated": len(chosen),
        "multimodal_families_evaluated": mm_fams,
        "text_families_evaluated": txt_fams,
        "variants_per_family": 4,
        "samples_per_variant": k_draws,
        "rollouts_per_family": 4 * k_draws,
        "variants_evaluated": len(chosen) * 4,
        "total_rollouts_evaluated": total_rollouts,
        "sampling_temperature": eff_temp,
        "pass_at_1": round(pass_at_1, 4),
        "family_pass_4": round(fam_pass_4, 4),
        "visual_family_pass_4": round(mm_fams_passed / max(1, mm_fams), 4) if mm_fams else None,
        "text_family_pass_4": round(txt_fams_passed / max(1, txt_fams), 4) if txt_fams else None,
        "family_reliability_gap": round(max(0.0, pass_at_1 - fam_pass_4), 4),
        "false_premise_family_pass_4": round(fp_families_passed / max(1, fp_families), 4) if fp_families else None,
        "ci95_halfwidth": _wilson_95_halfwidth(passed_families_all16, len(chosen)),
        "blooper_samples": blooper_samples,
        "highlight_samples": highlight_samples,
    }
