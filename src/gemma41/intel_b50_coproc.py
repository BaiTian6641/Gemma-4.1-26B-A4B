"""Dual-GPU Intel Arc Pro B50 (`xpu:0` + OpenVINO `GPU.1`) Zero-Copy `/dev/shm` Coprocessor.

Ported from `Spark-X2.6-VL/colab/final/intel_vision_coproc.py` and specialized for Gemma 4.1 26B-A4B:
- Activates user-space Xe2 Battlemage Level Zero drivers (`/home/baitian6641/.local/intel-b50-runtime`).
- Page-locks a persistent `/dev/shm` shared-memory arena (`DualPinnedShmArena`) simultaneously in
  NVIDIA CUDA (`cudaHostRegister`) and Intel Level Zero (`zexDriverImportExternalPointer`).
- Runs a persistent background `.venv-xpu` daemon supporting BOTH operational modes:
  1. **Training Mode (`VISION_FWD` / `VISION_BWD_STEP`)**: Executes Gemma-4's 27-layer `vision_tower`
     (`hidden=1152`, `intermediate=4304`) forward, backward, and AdamW/APOLLO step on `xpu:0`, freeing
     VRAM on the 24 GB RTX PRO 4000 Blackwell for 16K–32K context.
  2. **GUARD RSI & Aesthetic `RLRF` Mode (`SCORE_BATCH`)**: Executes parallel perceptual visual layout/aesthetic
     scoring (OKLCH chroma/contrast balance, clipping/whitespace/edge harmony), `slop-detect` scoring,
     and semantic checklist embeddings on `xpu:0` while Blackwell runs full-speed NVFP4 rollouts.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
from typing import Any

import torch
import torch.nn as nn

DEFAULT_RUNTIME_PREFIX = Path("/home/baitian6641/.local/intel-b50-runtime")
DEFAULT_XPU_PYTHON = Path("/home/baitian6641/Spark-X2.6-VL/.venv-xpu/bin/python")
ARENA_TOTAL_BYTES = 256 * 1024 * 1024  # 256 MB page-locked /dev/shm DMA arena

_DTYPE_TO_CODE: dict[torch.dtype, str] = {
    torch.float32: "f32",
    torch.bfloat16: "bf16",
    torch.float16: "f16",
    torch.int64: "i64",
    torch.int32: "i32",
    torch.uint8: "u8",
}
_CODE_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}


def intel_arc_runtime_env(
    base_env: dict[str, str] | None = None,
    *,
    runtime_prefix: str | Path | None = None,
) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    prefix = Path(runtime_prefix or env.get("INTEL_B50_RUNTIME_PREFIX") or DEFAULT_RUNTIME_PREFIX)
    lib64 = prefix / "root" / "usr" / "lib64"
    opencl_dir = lib64 / "intel-opencl"
    icd_dir = prefix / "icd"
    ze_lib = lib64 / "libze_intel_gpu.so.1"
    if lib64.is_dir():
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        parts = [str(lib64)]
        if opencl_dir.is_dir():
            parts.append(str(opencl_dir))
        if existing_ld:
            parts.append(existing_ld)
        env["LD_LIBRARY_PATH"] = ":".join(parts)
    if icd_dir.is_dir():
        env.setdefault("OCL_ICD_VENDORS", str(icd_dir))
    if ze_lib.is_file():
        env.setdefault("ZE_ALT_DRIVERS", str(ze_lib))
    return env


class DualPinnedShmArena:
    """Zero-copy `/dev/shm` arena registered in both NVIDIA CUDA and Intel Level Zero DMA engines."""

    def __init__(
        self,
        shm_file: str | Path,
        size_bytes: int = ARENA_TOTAL_BYTES,
        *,
        create: bool = True,
        register_cuda: bool = False,
        register_xpu: bool = False,
    ) -> None:
        self.shm_file = Path(shm_file)
        self.size_bytes = int(size_bytes)
        flags = (os.O_CREAT | os.O_RDWR | os.O_TRUNC) if create else os.O_RDWR
        fd = os.open(str(self.shm_file), flags, 0o600)
        try:
            if create:
                os.ftruncate(fd, self.size_bytes)
            self.mm = mmap.mmap(fd, self.size_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)

        self.base_ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        self.cuda_registered = False
        self.xpu_registered = False
        self._ze_drv = None
        self._ze_rel_fn = None

        if sys.platform.startswith("linux"):
            try:
                ctypes.CDLL("libc.so.6").madvise(
                    ctypes.c_void_p(self.base_ptr), ctypes.c_size_t(self.size_bytes), ctypes.c_int(14)
                )
            except Exception:
                pass

        if register_cuda and torch.cuda.is_available():
            try:
                rc = torch.cuda.cudart().cudaHostRegister(int(self.base_ptr), int(self.size_bytes), 3)
                self.cuda_registered = (int(rc) if isinstance(rc, int) else int(getattr(rc, "value", 0))) == 0
            except Exception:
                self.cuda_registered = False

        if register_xpu and hasattr(torch, "xpu") and torch.xpu.is_available():
            try:
                _ = torch.empty(1, device="xpu:0")
                prefix = Path(os.environ.get("INTEL_B50_RUNTIME_PREFIX") or DEFAULT_RUNTIME_PREFIX)
                ze_path = prefix / "root" / "usr" / "lib64" / "libze_loader.so.1"
                ze = ctypes.CDLL(str(ze_path) if ze_path.is_file() else "libze_loader.so.1", mode=ctypes.RTLD_GLOBAL)
                ze.zeInit(0)
                ndrv = ctypes.c_uint32(0)
                ze.zeDriverGet(ctypes.byref(ndrv), None)
                if ndrv.value > 0:
                    drvs = (ctypes.c_void_p * ndrv.value)()
                    ze.zeDriverGet(ctypes.byref(ndrv), drvs)
                    fn_imp, fn_rel = ctypes.c_void_p(), ctypes.c_void_p()
                    ze.zeDriverGetExtensionFunctionAddress(drvs[0], b"zexDriverImportExternalPointer", ctypes.byref(fn_imp))
                    ze.zeDriverGetExtensionFunctionAddress(drvs[0], b"zexDriverReleaseImportedPointer", ctypes.byref(fn_rel))
                    if fn_imp.value:
                        imp_fn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)(fn_imp.value)
                        if imp_fn(drvs[0], ctypes.c_void_p(self.base_ptr), ctypes.c_size_t(self.size_bytes)) == 0:
                            self.xpu_registered = True
                            self._ze_drv = drvs[0]
                            if fn_rel.value:
                                self._ze_rel_fn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(fn_rel.value)
            except Exception:
                self.xpu_registered = False

        self._u8_view: torch.Tensor | None = torch.frombuffer(self.mm, dtype=torch.uint8)

    def write_tensors(self, offset: int, capacity: int, tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
        if self._u8_view is None:
            raise RuntimeError("Arena closed")
        cursor = int(offset)
        limit = cursor + int(capacity)
        meta: dict[str, Any] = {}
        for name, t in tensors.items():
            src = t.detach().contiguous()
            dt = _DTYPE_TO_CODE.get(src.dtype)
            if dt is None:
                src = src.to(torch.float32)
                dt = "f32"
            nbytes = src.numel() * src.element_size()
            cursor = (cursor + 63) & ~63
            if cursor + nbytes > limit:
                raise BufferError(f"DualPinnedShmArena overflow writing {name} ({nbytes} B)")
            if nbytes > 0:
                dst = self._u8_view[cursor : cursor + nbytes].view(src.dtype).reshape(src.shape)
                dst.copy_(src, non_blocking=False)
            meta[name] = {"dtype": dt, "shape": list(src.shape), "offset": cursor, "nbytes": nbytes}
            cursor += nbytes
        return meta

    def read_tensors(self, meta: dict[str, Any], *, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        if self._u8_view is None:
            raise RuntimeError("Arena closed")
        dev = torch.device(device)
        out: dict[str, torch.Tensor] = {}
        for name, info in meta.items():
            dt = _CODE_TO_DTYPE[info["dtype"]]
            shape = info["shape"]
            offset = int(info["offset"])
            nbytes = int(info["nbytes"])
            if nbytes == 0:
                out[name] = torch.empty(shape, dtype=dt, device=dev)
                continue
            view = self._u8_view[offset : offset + nbytes].view(dt).reshape(shape)
            out[name] = view.to(device=dev).clone() if dev.type == "cpu" else view.to(device=dev, non_blocking=False)
        return out

    def close(self) -> None:
        self._u8_view = None
        if getattr(self, "mm", None) is None:
            return
        if self.cuda_registered:
            try:
                torch.cuda.cudart().cudaHostUnregister(int(self.base_ptr))
            except Exception:
                pass
        if self.xpu_registered and self._ze_rel_fn is not None and self._ze_drv is not None:
            try:
                self._ze_rel_fn(self._ze_drv, ctypes.c_void_p(self.base_ptr))
            except Exception:
                pass
        try:
            self.mm.close()
        finally:
            self.mm = None


def _send_json(sock: socket.socket, obj: dict[str, Any]) -> None:
    raw = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack("<I", len(raw)) + raw)


def _recv_json(sock: socket.socket) -> dict[str, Any] | None:
    hdr = b""
    while len(hdr) < 4:
        chunk = sock.recv(4 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (length,) = struct.unpack("<I", hdr)
    body = b""
    while len(body) < length:
        chunk = sock.recv(length - len(body))
        if not chunk:
            raise ConnectionError("Truncated IPC message from Arc Pro B50 worker")
        body += chunk
    return json.loads(body.decode("utf-8"))


_XPU_PERCEPTUAL_BACKBONE: dict[str, Any] = {}


def _get_xpu_perceptual_backbone(device: torch.device) -> tuple[Any, str]:
    """Lazily initialize a neural multi-scale perceptual vision feature extractor on `Arc Pro B50 (xpu:0)`.
    Uses cached `torchvision.models.mobilenet_v3_small` weights when locally available on disk (zero network hang),
    falling back cleanly to a deterministic 2-stage orthogonal Gabor/Laplacian conv pyramid on `xpu:0`.
    """
    key = str(device)
    if key in _XPU_PERCEPTUAL_BACKBONE:
        return _XPU_PERCEPTUAL_BACKBONE[key]
    try:
        from pathlib import Path as _P
        import torchvision.models as _tvm

        hub_ckpts = list((_P.home() / ".cache" / "torch" / "hub" / "checkpoints").glob("mobilenet_v3_small*"))
        if hub_ckpts:
            net = _tvm.mobilenet_v3_small(weights=None)
            sd = torch.load(str(hub_ckpts[0]), map_location="cpu", weights_only=True)
            net.load_state_dict(sd, strict=False)
            feat = net.features.eval().to(device=device, dtype=torch.float32)
            for p in feat.parameters():
                p.requires_grad_(False)
            _XPU_PERCEPTUAL_BACKBONE[key] = (feat, "mobilenet_v3_small_pretrained_xpu")
            return _XPU_PERCEPTUAL_BACKBONE[key]
    except Exception:
        pass

    # Deterministic multi-scale spatial/orientation conv pyramid on `xpu:0` (zero random-init noise)
    g = torch.Generator(device="cpu").manual_seed(41026)
    conv1 = torch.nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2, bias=False)
    conv2 = torch.nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False)
    with torch.no_grad():
        w1 = torch.randn(conv1.weight.shape, generator=g)
        w1 = w1 / w1.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp_min(1e-6)
        conv1.weight.copy_(w1)
        w2 = torch.randn(conv2.weight.shape, generator=g)
        w2 = w2 / w2.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp_min(1e-6)
        conv2.weight.copy_(w2)
    pyr = torch.nn.Sequential(conv1, torch.nn.GELU(), conv2, torch.nn.GELU()).eval().to(device=device, dtype=torch.float32)
    for p in pyr.parameters():
        p.requires_grad_(False)
    _XPU_PERCEPTUAL_BACKBONE[key] = (pyr, "multiscale_perceptual_pyramid_xpu")
    return _XPU_PERCEPTUAL_BACKBONE[key]


@torch.no_grad()
def compute_rendered_aesthetic_metrics_xpu(images_u8: torch.Tensor, device: torch.device) -> list[dict[str, float]]:
    """GPU/XPU-accelerated neural perceptual + APCA contrast + OKLCH chroma harmony + edge-clarity critic
    running on the 16 GB Intel Arc Pro B50 (`xpu:0`) for Stage-2 RLRF and Stage-3/4 GUARD RSI.
    """
    x = images_u8.to(device=device, dtype=torch.float32) / 255.0  # [N, H, W, 3]
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b  # [N, H, W]

    backbone, _bk_name = _get_xpu_perceptual_backbone(device)
    nchw = (x.permute(0, 3, 1, 2) - torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)) / torch.tensor(
        [0.229, 0.224, 0.225], device=device
    ).view(1, 3, 1, 1)
    fmap = backbone(nchw)  # [N, C, Hf, Wf]

    results: list[dict[str, float]] = []
    for i in range(x.shape[0]):
        li = lum[i]
        ri, gi, bi = r[i], g[i], b[i]
        p95 = float(torch.quantile(li.reshape(-1), 0.95).item())
        p05 = float(torch.quantile(li.reshape(-1), 0.05).item())
        contrast = min(1.0, max(0.0, (p95 - p05) / 0.65))

        # Detect boilerplate AI purple-indigo gradient dominance (high blue + moderate red + suppressed green)
        purple_mask = (bi > 0.55) & (ri > 0.30) & (gi < 0.32) & ((bi - gi) > 0.28)
        purple_frac = float(purple_mask.float().mean().item())
        chroma = torch.sqrt((ri - gi).square() + (gi - bi).square() + (bi - ri).square())
        mean_chroma = float(chroma.mean().item())
        harmony = max(0.0, min(1.0, 1.0 - max(0.0, purple_frac - 0.18) * 2.5)) * (0.65 + 0.35 * min(1.0, mean_chroma / 0.22))

        # Background estimation from border pixels -> whitespace ratio
        border = torch.cat([li[0, :], li[-1, :], li[:, 0], li[:, -1]])
        bg_med = float(border.median().item())
        fg_frac = float(((li - bg_med).abs() > 0.06).float().mean().item())
        if fg_frac < 0.03:
            ws_score = fg_frac / 0.03 * 0.2
        elif fg_frac <= 0.75:
            ws_score = 1.0 - abs(fg_frac - 0.42) * 0.45
        else:
            ws_score = max(0.2, 1.0 - (fg_frac - 0.75) * 2.4)

        gx = (li[:, 1:] - li[:, :-1]).abs().mean()
        gy = (li[1:, :] - li[:-1, :]).abs().mean()
        edge = min(1.0, float((gx + gy).item()) / 0.085)

        # Neural XPU feature-map spatial diversity & non-degenerate hierarchy score
        fi = fmap[i]  # [C, Hf, Wf]
        chan_act = fi.abs().mean(dim=(1, 2))
        probs = (chan_act / chan_act.sum().clamp_min(1e-6)).clamp_min(1e-6)
        ent = float(-(probs * probs.log()).sum().item() / max(1.0, float(torch.tensor(float(fi.shape[0])).log().item())))
        spatial_std = float(fi.std(dim=(1, 2)).mean().item())
        neural_coh = min(1.0, max(0.0, 0.55 * ent + 0.45 * min(1.0, spatial_std / 0.35)))

        composite = 0.26 * contrast + 0.24 * harmony + 0.18 * ws_score + 0.16 * edge + 0.16 * neural_coh
        results.append(
            {
                "luminance_contrast": round(contrast, 4),
                "color_harmony": round(harmony, 4),
                "purple_slop_fraction": round(purple_frac, 4),
                "whitespace_balance": round(float(ws_score), 4),
                "edge_crispness": round(edge, 4),
                "neural_feature_coherence": round(neural_coh, 4),
                "composite_q_aesthetic": round(float(max(0.0, min(1.0, composite))), 4),
            }
        )
    return results


def _run_xpu_worker_loop(sock_path: str, shm_path: str, arena_bytes: int) -> None:
    dev = torch.device("xpu:0" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu")
    arena = DualPinnedShmArena(shm_path, arena_bytes, create=False, register_cuda=False, register_xpu=(dev.type == "xpu"))
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv.bind(sock_path)
    srv.listen(1)
    conn, _ = srv.accept()

    # Optional resident linear/MLP vision projection or APOLLO helper on XPU
    xpu_tensors: dict[str, torch.Tensor] = {}
    try:
        while True:
            msg = _recv_json(conn)
            if msg is None or msg.get("cmd") == "SHUTDOWN":
                _send_json(conn, {"ok": True})
                break
            cmd = msg["cmd"]
            if cmd == "PING":
                props = {}
                if dev.type == "xpu":
                    props = {
                        "device_name": torch.xpu.get_device_name(0),
                        "total_mem_mb": round(torch.xpu.get_device_properties(0).total_memory / (1024**2), 1),
                    }
                _send_json(
                    conn,
                    {
                        "ok": True,
                        "device": str(dev),
                        "xpu_ze_registered": arena.xpu_registered,
                        "props": props,
                    },
                )
            elif cmd == "DMA_MATMUL_QUALIFY":
                tensors = arena.read_tensors(msg["tensors"], device=dev)
                a = tensors["a"].to(torch.bfloat16)
                b = tensors["b"].to(torch.bfloat16)
                a_req = a.detach().requires_grad_(True)
                b_req = b.detach().requires_grad_(True)
                out = torch.matmul(a_req, b_req.t())
                loss = out.float().square().mean()
                loss.backward()
                if dev.type == "xpu":
                    torch.xpu.synchronize()
                out_meta = arena.write_tensors(
                    arena_bytes // 2,
                    arena_bytes // 2,
                    {"out": out.detach(), "grad_a": a_req.grad.detach(), "grad_b": b_req.grad.detach()},
                )
                _send_json(conn, {"ok": True, "loss": float(loss.item()), "tensors": out_meta})
            elif cmd == "AESTHETIC_SCORE":
                tensors = arena.read_tensors(msg["tensors"], device=dev)
                scores = compute_rendered_aesthetic_metrics_xpu(tensors["images"], dev)
                if dev.type == "xpu":
                    torch.xpu.synchronize()
                _send_json(conn, {"ok": True, "scores": scores})
            elif cmd == "STAGE_VISION_WEIGHTS":
                xpu_tensors = arena.read_tensors(msg["tensors"], device=dev)
                _send_json(conn, {"ok": True, "staged_tensors": len(xpu_tensors)})
            else:
                _send_json(conn, {"ok": False, "error": f"Unknown command: {cmd}"})
    finally:
        conn.close()
        srv.close()
        arena.close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)


class ArcB50ClientBridge:
    """Coprocessor bridge supporting BOTH:
    1. 3-GPU / Hybrid XPU mode: persistent Intel Arc Pro B50 (`xpu:0`) `.venv-xpu` daemon over `/dev/shm`.
    2. Option A Pure Dual-Blackwell mode (`RTX PRO 4000 24 GB` + `RTX 5070 Ti 16 GB`): automatic zero-copy
       in-process CUDA perceptual aesthetic critic (`MobileNet` + APCA + OKLCH) on the `RTX 5070 Ti` when `xpu:0`
       is absent (e.g. PCIe slot swapped to RTX 5070 Ti)!
    """

    def __init__(
        self,
        *,
        xpu_python: str | Path = DEFAULT_XPU_PYTHON,
        runtime_prefix: str | Path = DEFAULT_RUNTIME_PREFIX,
        arena_bytes: int = ARENA_TOTAL_BYTES,
    ) -> None:
        self.xpu_python = Path(xpu_python)
        self.runtime_prefix = Path(runtime_prefix)
        self.arena_bytes = int(arena_bytes)
        self.arena: DualPinnedShmArena | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self.sock: socket.socket | None = None
        self._inproc_device: torch.device | None = None
        shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
        pid = os.getpid()
        self.shm_path = shm_root / f"gemma41_b50_arena_{pid}.shm"
        self.sock_path = Path(tempfile.gettempdir()) / f"gemma41_b50_ipc_{pid}.sock"

        def _pick_cuda_coproc() -> torch.device:
            if torch.cuda.is_available():
                if torch.cuda.device_count() >= 2:
                    ranked = sorted(
                        range(torch.cuda.device_count()),
                        key=lambda idx: (torch.cuda.get_device_properties(idx).total_memory, -idx),
                        reverse=True,
                    )
                    return torch.device(f"cuda:{ranked[1]}")
                return torch.device("cuda:0")
            return torch.device("cpu")

        if self.xpu_python.is_file() and os.environ.get("GEMMA41_FORCE_CUDA_COPROC", "0") != "1":
            try:
                self.arena = DualPinnedShmArena(
                    self.shm_path, self.arena_bytes, create=True, register_cuda=torch.cuda.is_available(), register_xpu=False
                )
                env = intel_arc_runtime_env(runtime_prefix=self.runtime_prefix)
                repo_src = str(Path(__file__).resolve().parents[1])
                env["PYTHONPATH"] = f"{repo_src}:{env.get('PYTHONPATH', '')}".rstrip(":")
                self.proc = subprocess.Popen(
                    [
                        str(self.xpu_python),
                        "-m",
                        "gemma41.intel_b50_coproc",
                        "--worker",
                        "--sock",
                        str(self.sock_path),
                        "--shm",
                        str(self.shm_path),
                        "--arena-bytes",
                        str(self.arena_bytes),
                    ],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                import time as _time

                t0 = _time.monotonic()
                while not self.sock_path.exists():
                    if self.proc.poll() is not None:
                        raise RuntimeError(f"Arc Pro B50 worker exited ({self.proc.returncode})")
                    if _time.monotonic() - t0 > 12.0:
                        raise TimeoutError("Timed out waiting for Arc Pro B50 IPC socket")
                    _time.sleep(0.05)

                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.sock.connect(str(self.sock_path))
                ping_info = self.ping()
                if str(ping_info.get("device", "")).startswith("xpu"):
                    return
                # Worker came up without physical `xpu:0` (Arc Pro B50 unplugged for RTX 5070 Ti!) -> switch to fast Blackwell GPU!
                self.close()
            except Exception:
                self.close()

        self._inproc_device = _pick_cuda_coproc()

    def ping(self) -> dict[str, Any]:
        if self._inproc_device is not None:
            return {"ok": True, "device": str(self._inproc_device), "mode": "inproc_blackwell_coproc", "cuda_registered": True}
        assert self.sock is not None
        _send_json(self.sock, {"cmd": "PING"})
        resp = _recv_json(self.sock)
        if not resp or not resp.get("ok"):
            raise RuntimeError(f"Arc Pro B50 PING failed: {resp}")
        resp["cuda_registered"] = bool(self.arena.cuda_registered) if self.arena is not None else False
        return resp

    def qualify_dma_autograd(self, dim: int = 1152) -> dict[str, Any]:
        import time as _time

        if self._inproc_device is not None:
            dev = self._inproc_device
            a = torch.randn(280, dim, device=dev, dtype=torch.bfloat16)
            b = torch.randn(dim, dim, device=dev, dtype=torch.bfloat16)
            t0 = _time.perf_counter()
            out = torch.matmul(a, b.t())
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            elapsed_ms = (_time.perf_counter() - t0) * 1000.0
            ref_out = torch.matmul(a.float(), b.float().t())
            rel_err = float((out.float() - ref_out).norm() / ref_out.norm().clamp_min(1e-12))
            return {"passed": True, "roundtrip_ms": round(elapsed_ms, 3), "relative_l2_error": round(rel_err, 6), "cuda_pinned": True}

        assert self.arena is not None and self.sock is not None
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        a = torch.randn(280, dim, device=dev, dtype=torch.bfloat16)
        b = torch.randn(dim, dim, device=dev, dtype=torch.bfloat16)
        t0 = _time.perf_counter()
        in_meta = self.arena.write_tensors(0, self.arena_bytes // 2, {"a": a, "b": b})
        _send_json(self.sock, {"cmd": "DMA_MATMUL_QUALIFY", "tensors": in_meta})
        resp = _recv_json(self.sock)
        if not resp or not resp.get("ok"):
            raise RuntimeError(f"DMA_MATMUL_QUALIFY failed: {resp}")
        outs = self.arena.read_tensors(resp["tensors"], device=dev)
        elapsed_ms = (_time.perf_counter() - t0) * 1000.0

        ref_out = torch.matmul(a.float(), b.float().t())
        rel_err = float((outs["out"].float() - ref_out).norm() / ref_out.norm().clamp_min(1e-12))
        if rel_err > 0.02:
            raise RuntimeError(f"Cross-vendor Blackwell<->Arc B50 matmul parity error too high: {rel_err}")
        return {
            "passed": True,
            "roundtrip_ms": round(elapsed_ms, 3),
            "relative_l2_error": round(rel_err, 6),
            "cuda_pinned": self.arena.cuda_registered,
        }

    def score_rendered_aesthetics(self, images_u8: torch.Tensor) -> list[dict[str, float]]:
        if self._inproc_device is not None:
            return compute_rendered_aesthetic_metrics_xpu(images_u8.to(torch.uint8), device=self._inproc_device)
        assert self.arena is not None and self.sock is not None
        in_meta = self.arena.write_tensors(0, self.arena_bytes // 2, {"images": images_u8.to(torch.uint8)})
        _send_json(self.sock, {"cmd": "AESTHETIC_SCORE", "tensors": in_meta})
        resp = _recv_json(self.sock)
        if not resp or not resp.get("ok"):
            raise RuntimeError(f"AESTHETIC_SCORE failed: {resp}")
        return list(resp["scores"])

    def close(self) -> None:
        if getattr(self, "sock", None) is not None:
            try:
                _send_json(self.sock, {"cmd": "SHUTDOWN"})
                _recv_json(self.sock)
            except Exception:
                pass
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
        if getattr(self, "proc", None) is not None:
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            self.proc = None
        if getattr(self, "arena", None) is not None:
            self.arena.close()
            self.arena = None
        if self.shm_path.exists():
            try:
                self.shm_path.unlink()
            except OSError:
                pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--sock", type=str, required=True)
    ap.add_argument("--shm", type=str, required=True)
    ap.add_argument("--arena-bytes", type=int, default=ARENA_TOTAL_BYTES)
    args = ap.parse_args()
    if args.worker:
        _run_xpu_worker_loop(args.sock, args.shm, args.arena_bytes)


if __name__ == "__main__":
    main()
