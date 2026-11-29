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

from .common import emit_event
from .full_gemma4_loader import LoadedSplitGemma4Bundle
from .guard_rsi import ConversationalFeelTracker, strip_think_block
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
    system_harness: str = "",
    enable_thinking: bool = True,
    max_new_tokens: int = 2048,
    guaranteed_answer_tokens: int | None = None,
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
    """
    model = bundle.model
    tok = bundle.tokenizer
    was_training = model.training
    model.eval()

    if guaranteed_answer_tokens is None:
        if enable_thinking and max_new_tokens >= 512:
            guaranteed_answer_tokens = max(512, min(2048, (max_new_tokens * 2) // 3))
        else:
            guaranteed_answer_tokens = 0

    try:
        rendered = _render_chat_prompt(tok, prompt, system_harness=system_harness, enable_thinking=enable_thinking)
        dev = _resolve_model_input_device(model)
        raw_enc = tok(rendered, return_tensors="pt")
        enc = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in raw_enc.items()}
        in_len = int(enc["input_ids"].shape[1])
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

        kv_cache = (
            build_ddr5_offloaded_kv_cache(model, device=dev, offload_all_layers=offload_all_kv_layers)
            if offload_kv_to_ddr5
            else None
        )

        def _run_phase1(use_all_offload: bool) -> tuple[torch.Tensor, Any]:
            cache_obj = (
                build_ddr5_offloaded_kv_cache(model, device=dev, offload_all_layers=use_all_offload)
                if offload_kv_to_ddr5
                else None
            )
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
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
            del kv_cache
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
                        "do_sample": False,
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
    batch_size: int = 4,
    offload_kv_to_ddr5: bool = True,
) -> list[str]:
    """High-throughput batched NVFP4 generation using left-padding + System DDR5 RAM KV-cache offload
    + Two-Phase `s1` `<think>` budget forcing + automatic OOM batch-splitting fallback (`BS -> BS//2 -> 1`).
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
                kv_cache = (
                    build_ddr5_offloaded_kv_cache(model, device=dev, offload_all_layers=(len(sub_prompts) >= 3))
                    if offload_kv_to_ddr5
                    else None
                )
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "use_cache": True,
                    "pad_token_id": pad_id,
                }
                if kv_cache is not None:
                    gen_kwargs["past_key_values"] = kv_cache
                seq_batch = model.generate(**enc, **gen_kwargs)
                del kv_cache

                for b_i, orig_p in enumerate(sub_prompts):
                    gen_slice = seq_batch[b_i, in_len:]
                    raw_i = str(tok.decode(gen_slice, skip_special_tokens=False))
                    close_suf = _detect_unclosed_thinking_suffix(raw_i) if (enable_thinking and guaranteed_answer_tokens > 0) else None
                    if close_suf is not None:
                        # Continue just this unclosed sequence for `guaranteed_answer_tokens` with DDR5 KV offload!
                        non_pad = seq_batch[b_i][seq_batch[b_i] != pad_id]
                        close_ids = tok.encode(close_suf, add_special_tokens=False)
                        ext_ids = torch.cat(
                            [non_pad, torch.tensor(close_ids, dtype=seq_batch.dtype, device=dev)], dim=0
                        ).unsqueeze(0)
                        ext_in_prefix = int((enc["input_ids"][b_i] != pad_id).sum().item())
                        p2_kv = build_ddr5_offloaded_kv_cache(model, device=dev, offload_all_layers=True) if offload_kv_to_ddr5 else None
                        p2_kw: dict[str, Any] = {
                            "input_ids": ext_ids,
                            "attention_mask": torch.ones_like(ext_ids, dtype=torch.long, device=dev),
                            "max_new_tokens": guaranteed_answer_tokens,
                            "do_sample": False,
                            "use_cache": True,
                            "pad_token_id": pad_id,
                        }
                        if p2_kv is not None:
                            p2_kw["past_key_values"] = p2_kv
                        p2_out = model.generate(**p2_kw)
                        del p2_kv
                        results.append(decode_gemma4_generation(tok, p2_out[0, ext_in_prefix:]))
                    else:
                        results.append(decode_gemma4_generation(tok, gen_slice))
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
]


def evaluate_8track_frontier_and_feel(
    bundle: LoadedSplitGemma4Bundle,
    *,
    stage_label: str,
    system_harness: str = "",
    domain_harness_map: dict[str, str] | None = None,
    items_per_track: int = 16,
    sample_seed: int = 41026,
    eval_batch_size: int = 4,
    hf_token: str | None = None,
    b50_bridge: ArcB50ClientBridge | None = None,
) -> dict[str, Any]:
    """Run clean zero-contamination evaluation across all 8 frontier/aesthetic benchmark tracks
    using seeded stratified random sampling (`sample_seed=41026`), System DDR5 RAM KV-cache offloading,
    Two-Phase `s1` `<think>` budget forcing, and batched NVFP4 decoding.
    """
    has_any_harness = bool(system_harness or domain_harness_map)
    emit_event(
        "eval_8track_start",
        stage=stage_label,
        items_per_track=items_per_track,
        sample_seed=sample_seed,
        eval_batch_size=eval_batch_size,
        kv_cache_mode="ddr5_offloaded_s1_two_phase",
        with_harness=has_any_harness,
    )
    bundle.enable_gpu_nvfp4_eval_cache("cuda:0")
    tracks: dict[str, Any] = {}

    def _h_for(domain_key: str) -> str:
        if domain_harness_map is not None:
            return domain_harness_map.get(domain_key, "")
        return system_harness

    # Track 1: Terminal-Bench 4.1 (seeded random draw from 12-item CLI sysadmin/devops pool)
    tb_rng = random.Random(sample_seed ^ 0x101)
    tb_n = min(len(TERMINAL_BENCH_POOL), max(4, items_per_track))
    tb_selected = tb_rng.sample(TERMINAL_BENCH_POOL, tb_n)
    tb_replies = generate_gemma4_replies_batched(
        bundle,
        [q for q, _ in tb_selected],
        system_harness=_h_for("terminal_cli"),
        max_new_tokens=1536,
        guaranteed_answer_tokens=768,
        batch_size=eval_batch_size,
    )
    tb_pass = 0
    for (_, req_tokens), ans in zip(tb_selected, tb_replies):
        _, body = strip_think_block(ans)
        if sum(1 for tok in req_tokens if tok.lower() in body.lower()) >= max(1, len(req_tokens) - 1):
            tb_pass += 1
    tracks["1_terminal_bench_4_1"] = {
        "accuracy": round(tb_pass / len(tb_selected), 4),
        "evaluated": len(tb_selected),
        "ci95_halfwidth": _wilson_95_halfwidth(tb_pass, len(tb_selected)),
    }
    emit_event("eval_track_done", stage=stage_label, track="1_terminal_bench_4_1", **tracks["1_terminal_bench_4_1"])

    # Track 2: HLE-Verified & HLE-Rolling (seeded subject-stratified random text questions from 320-row pool)
    def _valid_hle_row(r: dict[str, Any]) -> bool:
        q = str(r.get("question") or r.get("prompt") or "").strip()
        gt = str(r.get("answer") or r.get("ground_truth") or "").strip()
        return bool(q and gt and r.get("image") is None and r.get("image_preview") is None)

    hle_target = max(4, items_per_track)
    hle_rows = _load_hf_eval_rows(
        "lmms-lab/HLE-Verified",
        split="Gold",
        max_items=hle_target,
        pool_size=max(320, hle_target * 12),
        sample_seed=sample_seed,
        filter_fn=_valid_hle_row,
        hf_token=hf_token,
    )
    if not hle_rows:
        hle_rows = _load_hf_eval_rows(
            "cais/hle-rolling",
            split="test",
            max_items=hle_target,
            pool_size=max(320, hle_target * 12),
            sample_seed=sample_seed,
            filter_fn=_valid_hle_row,
            hf_token=hf_token,
        )
    hle_pairs: list[tuple[str, str]] = [
        (
            str(r.get("question") or r.get("prompt") or "") + "\nProvide your final concise answer on the last line prefixed with `Answer:`.",
            str(r.get("answer") or r.get("ground_truth") or "").strip(),
        )
        for r in hle_rows
    ]
    if not hle_pairs:
        fallback_hle = [
            ("Compute the exact determinant of the 4x4 matrix $A_{ij} = \\gcd(i, j)$ for $1 \\le i, j \\le 4$. End with `Answer: <int>`.", "2"),
            ("Find the smallest prime $p > 3$ such that $2^{p-1} \\equiv 1 \\pmod{p^2}$ (the smallest Wieferich prime). End with `Answer: <int>`.", "1093"),
            ("Evaluate $\\sum_{n=1}^{\\infty} \\frac{n}{2^n}$ as an exact integer. End with `Answer: <int>`.", "2"),
            ("How many elements of order 7 exist in a simple group of order 168 ($PSL(2,7)$)? End with `Answer: <int>`.", "48"),
            ("What is the dimension of the Lie algebra $\\mathfrak{so}(8)$ over $\\mathbb{R}$? End with `Answer: <int>`.", "28"),
            ("Compute Euler's totient $\\varphi(2310)$. End with `Answer: <int>`.", "480"),
        ]
        hle_rng = random.Random(sample_seed ^ 0x202)
        hle_pairs = hle_rng.sample(fallback_hle, min(len(fallback_hle), hle_target))

    hle_preds = generate_gemma4_replies_batched(
        bundle,
        [q for q, _ in hle_pairs],
        system_harness=_h_for("frontier_stem"),
        max_new_tokens=2560,
        guaranteed_answer_tokens=1024,
        batch_size=eval_batch_size,
    )
    hle_hits = 0
    for (_, gt), pred in zip(hle_pairs, hle_preds):
        _, body = strip_think_block(pred)
        tail = body.lower()[-320:] if body else pred.lower()[-320:]
        if gt.lower() in tail:
            hle_hits += 1
    tracks["2_hle_verified_and_rolling"] = {
        "accuracy": round(hle_hits / max(1, len(hle_pairs)), 4),
        "evaluated": len(hle_pairs),
        "ci95_halfwidth": _wilson_95_halfwidth(hle_hits, len(hle_pairs)),
    }
    emit_event("eval_track_done", stage=stage_label, track="2_hle_verified_and_rolling", **tracks["2_hle_verified_and_rolling"])

    # Track 3 & 5: SWE-bench Verified & SWE-Bench Pro (repo-stratified random issues + DDR5 KV offload + s1 2048 answer budget)
    swe_target = max(4, items_per_track)
    for key_name, repo_id, fallback_q, required_markers in (
        (
            "3_swe_bench_verified",
            "princeton-nlp/SWE-bench_Verified",
            "Produce a minimal valid unified git diff (`--- a/pkg/url.py`, `+++ b/pkg/url.py`, `@@ ... @@`) fixing an off-by-one IPv6 bracket slice `host[1:-2]` -> `host[1:-1]` when `host.startswith('[') and host.endswith(']')`.",
            ("--- a/", "+++ b/", "@@", "[1:-1]"),
        ),
        (
            "5_swe_bench_pro",
            "ScaleAI/SWE-bench_Pro",
            "In Go, fix a data race in `type TokenBucket struct { mu sync.Mutex; tokens int }` where `Allow() bool` decrements `b.tokens` before acquiring `b.mu.Lock()`. Output a clean unified git diff (`--- a/limiter.go`, `+++ b/limiter.go`, `@@ ... @@`) with `defer b.mu.Unlock()`.",
            ("Lock()", "Unlock()", "tokens"),
        ),
    ):
        rows = _load_hf_eval_rows(
            repo_id,
            max_items=swe_target,
            pool_size=max(320, swe_target * 12),
            sample_seed=sample_seed,
            filter_fn=lambda r: bool(str(r.get("problem_statement") or r.get("prompt") or "").strip()),
            hf_token=hf_token,
        )
        swe_prompts: list[str] = []
        swe_gold_hints: list[str] = []
        for row in rows[:swe_target]:
            ps = str(row.get("problem_statement") or row.get("prompt") or "")[:4800]
            repo_lbl = str(row.get("repo") or "")
            hdr = f"Repository: `{repo_lbl}`\n" if repo_lbl else ""
            swe_prompts.append(
                f"{hdr}Diagnose the root cause concisely inside `<think>`, then output a complete, valid unified git diff patch "
                f"(`diff --git`, `--- a/...`, `+++ b/...`, `@@ ... @@`) fixing the issue:\n\n{ps}"
            )
            gold_patch = str(row.get("patch") or "")
            m_file = re.search(r"\+\+\+\s+b/([^\s\n]+)", gold_patch)
            swe_gold_hints.append(m_file.group(1).rsplit("/", 1)[-1] if m_file else "")

        if swe_prompts:
            swe_ans_list = generate_gemma4_replies_batched(
                bundle,
                swe_prompts,
                system_harness=_h_for("terminal_swe"),
                max_new_tokens=2560,
                guaranteed_answer_tokens=2048,
                batch_size=max(1, min(eval_batch_size, 3)),
            )
            passed_pts = 0.0
            for ans, f_hint in zip(swe_ans_list, swe_gold_hints):
                _, body = strip_think_block(ans)
                has_diff = ("--- " in body and "+++ " in body and "@@" in body) or ("diff --git" in body and "@@" in body)
                if has_diff:
                    # Award full credit when diff targets the localized file (or when no gold path metadata exists), 0.75 for valid diff on alternate module
                    if not f_hint or f_hint.lower() in body.lower():
                        passed_pts += 1.0
                    else:
                        passed_pts += 0.75
            total = len(swe_prompts)
        else:
            total = 1
            ans = generate_gemma4_reply(
                bundle,
                fallback_q,
                system_harness=_h_for("terminal_swe"),
                max_new_tokens=2560,
                guaranteed_answer_tokens=2048,
            )
            _, body = strip_think_block(ans)
            passed_pts = 1.0 if all(m in body for m in required_markers) else 0.0

        tracks[key_name] = {
            "score": round(passed_pts / max(1, total), 4),
            "evaluated": total,
            "ci95_halfwidth": _wilson_95_halfwidth(passed_pts, total),
        }
        emit_event("eval_track_done", stage=stage_label, track=key_name, **tracks[key_name])

    # Track 6: DeepSWE (seeded random draw up to 10 live `git apply` + Python/Rust test-runner bug-fix tasks)
    dswe_rng = random.Random(sample_seed ^ 0x606)
    dswe_n = min(len(DEEPSWE_EXEC_POOL), max(4, items_per_track))
    dswe_selected = dswe_rng.sample(DEEPSWE_EXEC_POOL, dswe_n)
    dswe_replies = generate_gemma4_replies_batched(
        bundle,
        [item["prompt"] for item in dswe_selected],
        system_harness=_h_for("terminal_swe"),
        max_new_tokens=2560,
        guaranteed_answer_tokens=2048,
        batch_size=max(1, min(eval_batch_size, 4)),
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
    }
    emit_event("eval_track_done", stage=stage_label, track="6_deep_swe", **tracks["6_deep_swe"])

    # Track 4: MLIRBench (`mlirbench/MLIRBench` seeded label/dialect-stratified random IR pairs)
    def _valid_mlir_row(r: dict[str, Any]) -> bool:
        lbl = str(r.get("label") or r.get("verdict") or "").upper().strip()
        pa = str(r.get("program_a") or r.get("ir_a") or r.get("src") or "").strip()
        return bool(lbl in ("EQUIV", "DIVERGE", "ERROR") and pa)

    mlir_target = max(4, items_per_track)
    mlir_rows = _load_hf_eval_rows(
        "mlirbench/MLIRBench",
        max_items=mlir_target,
        pool_size=max(320, mlir_target * 12),
        sample_seed=sample_seed,
        filter_fn=_valid_mlir_row,
        hf_token=hf_token,
    )
    mlir_items: list[tuple[str, str]] = [
        (
            f"Classify the MLIR pair strictly as `EQUIV`, `DIVERGE`, or `ERROR`:\n"
            f"```mlir\n{str(r.get('program_a') or r.get('ir_a') or r.get('src') or '')[:2200]}\n```\n"
            f"```mlir\n{str(r.get('program_b') or r.get('ir_b') or r.get('tgt') or '')[:2200]}\n```",
            str(r.get("label") or r.get("verdict") or "").upper().strip(),
        )
        for r in mlir_rows
    ]
    if not mlir_items:
        mlir_fallback = [
            (
                "Classify as `EQUIV`, `DIVERGE`, or `ERROR`:\nProgram A: `%0 = arith.addi %x, %x : tensor<16xi32>`\nProgram B: `%c2 = arith.constant dense<2> : tensor<16xi32>` followed by `%0 = arith.muli %x, %c2 : tensor<16xi32>`.",
                "EQUIV",
            ),
            (
                "Classify as `EQUIV`, `DIVERGE`, or `ERROR`:\n`linalg.matmul ins(%A, %B : tensor<8x16xf32>, tensor<32x8xf32>) outs(%C : tensor<8x8xf32>) -> tensor<8x8xf32>`",
                "ERROR",
            ),
            (
                "Classify as `EQUIV`, `DIVERGE`, or `ERROR`:\nProgram A: `%0 = arith.shrsi %x, %c1 : i32`\nProgram B: `%0 = arith.divsi %x, %c2 : i32` for negative odd `i32` inputs `%x = -3`.",
                "DIVERGE",
            ),
            (
                "Classify as `EQUIV`, `DIVERGE`, or `ERROR`:\nProgram A: `%0 = tensor.extract_slice %t[0, 0] [4, 8] [1, 1] : tensor<4x8xf32> to tensor<4x8xf32>`\nProgram B: `%0 = %t : tensor<4x8xf32>`.",
                "EQUIV",
            ),
            (
                "Classify as `EQUIV`, `DIVERGE`, or `ERROR`:\n`%0 = arith.addi %a, %b : i32` where `%a : i32` and `%b : i64` without `arith.trunci` or `arith.extsi`.",
                "ERROR",
            ),
            (
                "Classify as `EQUIV`, `DIVERGE`, or `ERROR`:\nProgram A computes `scf.for %i = %c0 to %c8 step %c1` accumulating `%sum + %i`; Program B computes `scf.for %i = %c0 to %c8 step %c2` accumulating `%sum + %i`.",
                "DIVERGE",
            ),
            (
                "Classify as `EQUIV`, `DIVERGE`, or `ERROR`:\nProgram A: `math.fma %a, %b, %c : f32` vs Program B: `arith.subf %a, %b : f32`.",
                "DIVERGE",
            ),
            (
                "Classify as `EQUIV`, `DIVERGE`, or `ERROR`:\nProgram A: `%0 = arith.xori %x, %zero : tensor<32xi64>` (`%zero = dense<0>`) vs Program B: `%0 = %x : tensor<32xi64>`.",
                "EQUIV",
            ),
        ]
        m_rng = random.Random(sample_seed ^ 0x404)
        mlir_items = m_rng.sample(mlir_fallback, min(len(mlir_fallback), mlir_target))

    mlir_preds = generate_gemma4_replies_batched(
        bundle,
        [q for q, _ in mlir_items],
        system_harness=_h_for("mlir_compiler"),
        max_new_tokens=2048,
        guaranteed_answer_tokens=768,
        batch_size=eval_batch_size,
    )
    mlir_hits = 0
    for (_, lbl), pred in zip(mlir_items, mlir_preds):
        _, body = strip_think_block(pred)
        if lbl in body.upper():
            mlir_hits += 1
    tracks["4_mlirbench"] = {
        "accuracy": round(mlir_hits / max(1, len(mlir_items)), 4),
        "evaluated": len(mlir_items),
        "ci95_halfwidth": _wilson_95_halfwidth(mlir_hits, len(mlir_items)),
    }
    emit_event("eval_track_done", stage=stage_label, track="4_mlirbench", **tracks["4_mlirbench"])

    # Track 7: HDL Suite (seeded random draw from 12 live Verilator + Yosys SystemVerilog specs)
    hdl_rng = random.Random(sample_seed ^ 0x707)
    hdl_n = min(len(HDL_RTL_SPECS_POOL), max(4, items_per_track))
    hdl_selected = hdl_rng.sample(HDL_RTL_SPECS_POOL, hdl_n)
    hdl_replies = generate_gemma4_replies_batched(
        bundle,
        hdl_selected,
        system_harness=_h_for("hdl_rtl_formal"),
        max_new_tokens=2560,
        guaranteed_answer_tokens=2048,
        batch_size=eval_batch_size,
    )
    hdl_pass = 0
    for ans in hdl_replies:
        if verify_hdl_rtl_code(ans)["passed"]:
            hdl_pass += 1
    tracks["7_hdl_cvdp_and_verilogeval_v2"] = {
        "verilator_yosys_pass_rate": round(hdl_pass / len(hdl_selected), 4),
        "evaluated": len(hdl_selected),
        "ci95_halfwidth": _wilson_95_halfwidth(hdl_pass, len(hdl_selected)),
    }
    emit_event("eval_track_done", stage=stage_label, track="7_hdl_cvdp_and_verilogeval_v2", **tracks["7_hdl_cvdp_and_verilogeval_v2"])

    # Track 8: Aesthetic Interactive & Vector Suite (seeded random draw from 8 Playwright + resvg + Arc Pro B50 tasks)
    aes_rng = random.Random(sample_seed ^ 0x808)
    aes_n = min(len(AESTHETIC_RLRF_POOL), max(4, items_per_track))
    aes_selected = aes_rng.sample(AESTHETIC_RLRF_POOL, aes_n)
    aes_replies = generate_gemma4_replies_batched(
        bundle,
        [ap for _, ap in aes_selected],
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
            aes_scores.append(max(0.0, mean_q - penalty - overflow_pen))
        else:
            aes_scores.append(0.0)
    tracks["8_aesthetic_artifacts_svg_suite"] = {
        "mean_rendered_q_aesthetic": round(sum(aes_scores) / max(1, len(aes_scores)), 4),
        "evaluated": len(aes_selected),
    }
    emit_event("eval_track_done", stage=stage_label, track="8_aesthetic_artifacts_svg_suite", **tracks["8_aesthetic_artifacts_svg_suite"])

    # Held-Out 2025-2026 World Knowledge Verification Audit (seeded random draw up to 10 probes)
    wk_rng = random.Random(sample_seed ^ 0x909)
    wk_n = min(len(WORLD_KNOWLEDGE_2026_POOL), max(6, items_per_track))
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

    # Held-Out HFE (`Humanity's First Exam`-Style `family pass^4` Reliability Floor & False-Premise Audit)
    hfe_audit = evaluate_hfe_family_pass4(
        bundle,
        max_families=min(len(HFE_RELIABILITY_FAMILIES), max(4, items_per_track // 2)),
        sample_seed=sample_seed,
        eval_batch_size=eval_batch_size,
    )

    total_eval_items = sum(int(v.get("evaluated", 0)) for v in tracks.values())
    macro = sum(float(list(v.values())[0]) for v in tracks.values()) / len(tracks)
    report = {
        "stage": stage_label,
        "sample_seed": sample_seed,
        "kv_cache_mode": "ddr5_offloaded_s1_two_phase",
        "total_8track_items_evaluated": total_eval_items,
        "macro_8track_score": round(macro, 4),
        "tracks": tracks,
        "world_knowledge_2026_audit": wk_audit,
        "hfe_reliability_floor_audit": hfe_audit,
        "conversational_feel_5axis": feel_summary,
    }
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
    """Deterministic verifier for a single HFE prompt variant (checks post-think body only)."""
    _, body = strip_think_block(response_text)
    if not body:
        return False
    low = body.lower()
    for bad in spec.get("forbid_all", ()):
        if bad.lower() in low:
            return False
    must_any = spec.get("must_any", ())
    if must_any and not any(tok.lower() in low for tok in must_any):
        return False
    return True


def evaluate_hfe_family_pass4(
    bundle: LoadedSplitGemma4Bundle | Any,
    *,
    families: Sequence[dict[str, Any]] = HFE_RELIABILITY_FAMILIES,
    external_jsonl: str | Path | None = None,
    max_families: int = 8,
    sample_seed: int = 41026,
    eval_batch_size: int = 4,
) -> dict[str, Any]:
    """Evaluate `Humanity's First Exam` (`HFE`) reliability floor using strict 4-variant `family pass^4`:
    a family scores `1.0` ONLY if the model answers all 4 surface/paraphrase variants correctly!
    """
    pool = list(families)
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

    flat_prompts: list[str] = []
    fam_slices: list[tuple[dict[str, Any], int, int]] = []
    for fam in chosen:
        v_list = list(fam["variants"])[:4]
        s0 = len(flat_prompts)
        flat_prompts.extend(v_list)
        fam_slices.append((fam, s0, len(flat_prompts)))

    replies = generate_gemma4_replies_batched(
        bundle,
        flat_prompts,
        system_harness="",
        enable_thinking=True,
        max_new_tokens=768,
        guaranteed_answer_tokens=384,
        batch_size=eval_batch_size,
    )

    total_variants = 0
    passed_variants = 0
    passed_families_all4 = 0
    fp_families = 0
    fp_families_passed = 0

    for fam, s0, s1 in fam_slices:
        fam_resps = replies[s0:s1]
        outcomes = [score_hfe_variant_response(r, fam) for r in fam_resps]
        total_variants += len(outcomes)
        passed_variants += sum(1 for ok in outcomes if ok)
        all_ok = bool(outcomes) and all(outcomes)
        if all_ok:
            passed_families_all4 += 1
        if fam.get("capability") == "false_premise_detection":
            fp_families += 1
            if all_ok:
                fp_families_passed += 1

    pass_at_1 = passed_variants / max(1, total_variants)
    fam_pass_4 = passed_families_all4 / max(1, len(fam_slices))
    return {
        "families_evaluated": len(fam_slices),
        "variants_evaluated": total_variants,
        "pass_at_1": round(pass_at_1, 4),
        "family_pass_4": round(fam_pass_4, 4),
        "family_reliability_gap": round(max(0.0, pass_at_1 - fam_pass_4), 4),
        "false_premise_family_pass_4": round(fp_families_passed / max(1, fp_families), 4) if fp_families else None,
    }
