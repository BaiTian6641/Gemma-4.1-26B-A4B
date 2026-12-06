"""Automatic multi-process worker bootstrap for the Qwen4 BiCortical vLLM plugin.

When `PYTHONPATH=src/gemma41/qwen4_engine/vllm_plugin_bootstrap:src` and `VLLM_QWEN4_BICORTICAL_PLUGIN=1`
are set, EVERY spawned vLLM process (API server, EngineCore, PP=2 Worker-0 on RTX PRO 4000, PP=2 Worker-1
on RTX 5070 Ti) registers `register_qwen4_bicortical_vllm_plugin()` automatically with ZERO edits to vLLM!
"""
import os

if os.environ.get("VLLM_QWEN4_BICORTICAL_PLUGIN", "0").strip() in ("1", "true", "True"):
    try:
        from gemma41.qwen4_engine.vllm_bicortical_plugin import register_qwen4_bicortical_vllm_plugin

        register_qwen4_bicortical_vllm_plugin()
    except Exception as _exc:  # pragma: no cover
        import sys

        print(f"[Qwen4-BiCortical-Bootstrap] Deferred/skipped plugin init: {_exc}", file=sys.stderr)
