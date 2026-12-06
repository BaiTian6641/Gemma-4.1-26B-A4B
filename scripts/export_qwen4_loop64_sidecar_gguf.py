#!/usr/bin/env python3
"""Zero-Dependency Pure-Python GGUF v3 Sidecar Exporter for `qwen4_loop64_controller.pt` (`llama.cpp` / Edge Runtime).

Converts a trained `qwen4_loop64_controller.pt` (both v1 `v6` and v2 `v6.1+` schemas) into a compact F16/F32
`qwen4_bicortical_controller.gguf` sidecar (`~18-28 MB`) with pre-baked Sinkhorn `P_static` and `SO(4)` matrices
so `llama.cpp` (`llm_build_qwen4`) can load and run `BiCorticalVerticalMHC` + `SB8` MoE refinement on Metal / CUDA /
Vulkan / CPU without iterative Sinkhorn kernels!
"""
from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.qwen4_engine.qwen4_loop64 import _quat_to_so4_rotation, sinkhorn_knopp_birkhoff

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
ALIGNMENT = 32


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(k: str, v: str) -> bytes:
    return _pack_str(k) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_str(v)


def _pack_kv_u32(k: str, v: int) -> bytes:
    return _pack_str(k) + struct.pack("<II", GGUF_TYPE_UINT32, int(v))


def _pack_kv_f32(k: str, v: float) -> bytes:
    return _pack_str(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, float(v))


def _pack_kv_u32_array(k: str, vals: list[int]) -> bytes:
    return (
        _pack_str(k)
        + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_UINT32, len(vals))
        + b"".join(struct.pack("<I", int(v)) for v in vals)
    )


def _align_up(n: int, align: int = ALIGNMENT) -> int:
    rem = n % align
    return n if rem == 0 else n + (align - rem)


def export_sidecar_gguf(in_pt: Path, out_gguf: Path, *, f16_weights: bool = True) -> dict[str, Any]:
    payload = torch.load(in_pt, map_location="cpu", weights_only=False)
    cfg = payload.get("cfg") or {}
    sd: dict[str, torch.Tensor] = payload.get("state_dict") or {}

    tensors: list[tuple[str, np.ndarray, int]] = []

    def _add(name: str, t: torch.Tensor, *, force_f32: bool = False) -> None:
        arr = t.detach().cpu().float().contiguous()
        use_f16 = bool(f16_weights and not force_f32 and arr.ndim >= 2 and arr.numel() >= 256)
        if use_f16:
            np_arr = arr.to(torch.float16).numpy()
            t_type = GGML_TYPE_F16
        else:
            np_arr = arr.numpy().astype(np.float32, copy=False)
            t_type = GGML_TYPE_F32
        tensors.append((name, np.ascontiguousarray(np_arr), t_type))

    # Export all controller tensors with canonical clean names + pre-baked Sinkhorn/SO(4) matrices for llama.cpp!
    for k, v in sorted(sd.items()):
        _add(f"q4bc.{k}", v)
        if k.endswith(".mix_logits") and v.ndim == 2:
            p_baked = sinkhorn_knopp_birkhoff(v.float(), iters=int(cfg.get("sinkhorn_iters", 20)))
            _add(f"q4bc.{k.replace('.mix_logits', '.p_static_baked')}", p_baked, force_f32=True)

    # Pre-bake per-hub SO(4) matrices if BiCorticalVerticalMHC v2 oHC quaternions are present
    ql_k = "cortical_vertical_mhc.ohc_quat_left"
    qr_k = "cortical_vertical_mhc.ohc_quat_right"
    if ql_k in sd and qr_k in sd:
        r_baked = _quat_to_so4_rotation(sd[ql_k].float(), sd[qr_k].float())
        _add("q4bc.cortical_vertical_mhc.ohc_so4_baked", r_baked, force_f32=True)

    sb8 = cfg.get("math_physics_subloop") or [32, 35]
    kv_entries = [
        _pack_kv_str("general.architecture", "qwen4_bicortical_sidecar"),
        _pack_kv_u32("qwen4.bicortical.version", 2 if cfg.get("vertical_v2_compartment_split") else 1),
        _pack_kv_u32("qwen4.bicortical.hidden_size", int(cfg.get("hidden_size", 2048))),
        _pack_kv_u32("qwen4.bicortical.hc_count", int(cfg.get("hc_count", 4))),
        _pack_kv_u32("qwen4.bicortical.num_experts", int(cfg.get("num_experts", 256))),
        _pack_kv_u32_array("qwen4.bicortical.landmarks", [5, 14, 19, 24, 27, 31, 34, 35]),
        _pack_kv_u32_array("qwen4.bicortical.sb8_range", [int(sb8[0]), int(sb8[1])]),
        _pack_kv_f32("qwen4.bicortical.sfa_gamma", float(cfg.get("sfa_decay_gamma", 0.70))),
        _pack_kv_f32("qwen4.bicortical.mp_halt_threshold", float(cfg.get("mp_halt_threshold", 0.65))),
    ]

    # Build tensor info table & byte offsets (GGUF stores ne[] in reverse/ggml order: fastest-varying dim first)
    tensor_infos: list[bytes] = []
    cur_offset = 0
    raw_chunks: list[bytes] = []
    for name, arr, ggml_type in tensors:
        ggml_dims = list(reversed(arr.shape)) if arr.ndim > 0 else [1]
        info = (
            _pack_str(name)
            + struct.pack("<I", len(ggml_dims))
            + b"".join(struct.pack("<Q", int(d)) for d in ggml_dims)
            + struct.pack("<IQ", int(ggml_type), int(cur_offset))
        )
        tensor_infos.append(info)
        data = arr.tobytes()
        pad_len = _align_up(len(data)) - len(data)
        raw_chunks.append(data + (b"\x00" * pad_len))
        cur_offset += len(data) + pad_len

    header = (
        GGUF_MAGIC
        + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_entries))
        + b"".join(kv_entries)
        + b"".join(tensor_infos)
    )
    header_pad = _align_up(len(header)) - len(header)

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    with out_gguf.open("wb") as f:
        f.write(header)
        if header_pad:
            f.write(b"\x00" * header_pad)
        for chunk in raw_chunks:
            f.write(chunk)

    total_bytes = out_gguf.stat().st_size
    return {"out_gguf": str(out_gguf), "tensors": len(tensors), "bytes": total_bytes, "mb": round(total_bytes / (1024 * 1024), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Qwen4 BiCortical Loop Controller Sidecar to GGUF v3 for llama.cpp")
    ap.add_argument("--in-pt", type=Path, required=True, help="Path to qwen4_loop64_controller.pt")
    ap.add_argument("--out-gguf", type=Path, required=True, help="Output .gguf sidecar path")
    ap.add_argument("--fp32", action="store_true", help="Keep all tensors FP32 instead of F16 weights")
    args = ap.parse_args()
    res = export_sidecar_gguf(args.in_pt, args.out_gguf, f16_weights=not args.fp32)
    print(f"[GGUF-Sidecar] Exported {res['out_gguf']} | tensors={res['tensors']} | size={res['mb']} MB", flush=True)


if __name__ == "__main__":
    main()
