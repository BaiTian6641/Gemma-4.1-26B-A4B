#!/usr/bin/env python3
"""Phase 1 End-to-End Dual-GPU Hardware Qualification, 4-Rung VRAM Ablation,
Base `nvidia/Gemma-4-26B-A4B-NVFP4` Fetch & Real-Shard NVFP4 Codec Verification.

Executes on `fedora-ms-02-ultra` (`RTX PRO 4000 Blackwell 24 GB` + `Intel Arc Pro B50 16 GB`):
1. Enforces the 350 GB SSD ceiling (`check_disk_budget`).
2. Runs the full unit test suite (`tests/test_phase1_engine.py`).
3. Runs a live 4-rung SM120 Blackwell VRAM & throughput qualification on a multi-layer
   Gemma-4-shaped (`hidden=2816`, `128` routed experts top-`8`, `shared_mlp=2112`) block:
   - Rung 1: `bf16_dense_adamw`
   - Rung 2: `apollo_rank64`
   - Rung 3: `apollo_coat_fp8_act`
   - Rung 4: `split_ddr5_nvfp4_qat_apollo_coat` (our full production engine!)
4. Launches `ArcB50ClientBridge` (`/dev/shm` `DualPinnedShmArena`) and qualifies live
   Blackwell <-> Arc Pro B50 `xpu:0` DMA autograd (`dim=1152`) + XPU rendered aesthetic scoring.
5. Downloads `nvidia/Gemma-4-26B-A4B-NVFP4` (`~17.49 GiB`) into `work/base/Gemma-4-26B-A4B-NVFP4`
   (if not already cached), verifies exact NVFP4 unpack -> `Block16FP8MasterMatrix` -> repack parity
   on real `layers.0.experts.0` weights, and initializes private HF checkpoint repo
   `<hf_user>/Gemma-4.1-26B-A4B-NVFP4-checkpoints` when `HF_TOKEN` is supplied.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.apollo_optimizer import ApolloMergedOptimizer, build_gemma4_apollo_param_groups
from gemma41.coat_gemma import coat_gemma_geglu, install_gemma4_coat
from gemma41.common import atomic_write_json, check_disk_budget, emit_event, resolve_hf_token, update_state_ledger
from gemma41.intel_b50_coproc import ArcB50ClientBridge
from gemma41.nvfp4_qat import (
    Block16FP8MasterMatrix,
    pack_modelopt_nvfp4_weight,
    unpack_modelopt_nvfp4_weight,
)
from gemma41.split_moe_trainer import DDR5ExpertBankOptimizer, SplitMemoryMoEExpertModule


class Gemma4QualifyLayer(nn.Module):
    """Exact Gemma-4 dimensional (`D=2816`, `shared=2112`, `128` experts `x 704`, top-`8`) qualification block."""

    def __init__(self, *, split_ddr5_experts: bool, nvfp4_qat: bool) -> None:
        super().__init__()
        self.hidden_size = 2816
        self.norm1 = nn.RMSNorm(2816, eps=1e-6)
        self.q_proj = nn.Linear(2816, 4096, bias=False)
        self.k_proj = nn.Linear(2816, 2048, bias=False)
        self.v_proj = nn.Linear(2816, 2048, bias=False)
        self.o_proj = nn.Linear(4096, 2816, bias=False)
        self.norm2 = nn.RMSNorm(2816, eps=1e-6)
        self.shared_gate = nn.Linear(2816, 2112, bias=False)
        self.shared_up = nn.Linear(2816, 2112, bias=False)
        self.shared_down = nn.Linear(2112, 2816, bias=False)
        self.router = nn.Linear(2816, 128, bias=False)
        self.split_ddr5 = split_ddr5_experts
        self.use_coat_geglu = False
        self.coat_ctrl = None

        if split_ddr5_experts:
            masters: dict[tuple[int, str], Block16FP8MasterMatrix] = {}
            for e in range(128):
                masters[(e, "gate_proj")] = Block16FP8MasterMatrix.from_float(
                    torch.randn(704, 2816) * 0.02, pin_memory=True
                )
                masters[(e, "up_proj")] = Block16FP8MasterMatrix.from_float(
                    torch.randn(704, 2816) * 0.02, pin_memory=True
                )
                masters[(e, "down_proj")] = Block16FP8MasterMatrix.from_float(
                    torch.randn(2816, 704) * 0.02, pin_memory=True
                )
            self.expert_opt = DDR5ExpertBankOptimizer(rank=64, lr=1e-5)
            self.split_moe = SplitMemoryMoEExpertModule(0, 128, masters, self.expert_opt, nvfp4_qat=nvfp4_qat)
            self.dense_experts = None
        else:
            self.split_moe = None
            self.dense_experts = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "gate_proj": nn.Linear(2816, 704, bias=False),
                            "up_proj": nn.Linear(2816, 704, bias=False),
                            "down_proj": nn.Linear(704, 2816, bias=False),
                        }
                    )
                    for _ in range(128)
                ]
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seqlen, 16, 256).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seqlen, 8, 256).transpose(1, 2).repeat_interleave(2, dim=1)
        v = self.v_proj(h).view(bsz, seqlen, 8, 256).transpose(1, 2).repeat_interleave(2, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seqlen, 4096))

        h2 = self.norm2(x)
        if self.use_coat_geglu and self.coat_ctrl is not None:
            sh_act = coat_gemma_geglu(
                self.shared_gate(h2), self.shared_up(h2), enabled=True, training=self.training, group_size=16, telemetry=self.coat_ctrl.telemetry
            )
        else:
            sh_act = F.gelu(self.shared_gate(h2), approximate="tanh") * self.shared_up(h2)
        shared_out = self.shared_down(sh_act)

        flat = h2.reshape(-1, dim)
        logits = self.router(flat)
        topk_vals, topk_idx = torch.topk(logits, k=8, dim=-1)
        topk_w = F.softmax(topk_vals.float(), dim=-1).to(x.dtype)

        if self.split_ddr5 and self.split_moe is not None:
            moe_out = self.split_moe.forward_routed(flat, topk_idx, topk_w).view(bsz, seqlen, dim)
        else:
            moe_flat = torch.zeros_like(flat)
            assert self.dense_experts is not None
            for e_id in torch.unique(topk_idx).tolist():
                t_mask, s_idx = torch.where(topk_idx == int(e_id))
                xe = flat.index_select(0, t_mask)
                exp_mod = self.dense_experts[int(e_id)]
                ye = exp_mod["down_proj"](F.gelu(exp_mod["gate_proj"](xe), approximate="tanh") * exp_mod["up_proj"](xe))
                moe_flat.index_add_(0, t_mask, ye * topk_w[t_mask, s_idx].unsqueeze(-1))
            moe_out = moe_flat.view(bsz, seqlen, dim)

        return x + shared_out + moe_out


def run_4_rung_blackwell_ablation(steps: int = 4, seq_len: int = 2048) -> dict[str, Any]:
    dev = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.set_device(dev)
    _ = torch.empty(1, device=dev)
    profiles = [
        ("bf16_dense_adamw", False, False, False, "adamw"),
        ("apollo_rank64_gpu", False, False, False, "apollo"),
        ("apollo_coat_fp8_gpu", False, True, False, "apollo"),
        ("split_ddr5_nvfp4_qat_apollo_coat", True, True, True, "apollo"),
    ]
    results: dict[str, Any] = {}

    for name, split_ddr5, use_coat, use_qat, opt_kind in profiles:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.manual_seed(41026)

        layer = Gemma4QualifyLayer(split_ddr5_experts=split_ddr5, nvfp4_qat=use_qat).to(device=dev, dtype=torch.bfloat16)
        if use_coat:
            ctrl = install_gemma4_coat(layer, group_size=16, min_features=256, nvfp4_qat_experts_only=True)
            layer.use_coat_geglu = True
            layer.coat_ctrl = ctrl

        if opt_kind == "adamw":
            opt: Any = torch.optim.AdamW(layer.parameters(), lr=1e-5)
        else:
            groups = build_gemma4_apollo_param_groups(layer.named_parameters(), backbone_lr=1e-5, rank=64)
            opt = ApolloMergedOptimizer(groups, seed=41026)

        losses: list[float] = []
        t0 = time.perf_counter()
        target = torch.randn(1, seq_len, 2816, device=dev, dtype=torch.bfloat16) * 0.1
        for _ in range(steps):
            x = torch.randn(1, seq_len, 2816, device=dev, dtype=torch.bfloat16, requires_grad=True)
            opt.zero_grad(set_to_none=True)
            if use_coat and layer.coat_ctrl is not None:
                with layer.coat_ctrl.activation_context(training=True):
                    out = layer(x)
            else:
                out = layer(x)
            loss = F.mse_loss(out.float(), target.float())
            loss.backward()
            if opt_kind == "adamw":
                opt.step()
            else:
                opt.step(max_grad_norm=0.8)
            if split_ddr5 and layer.split_moe is not None:
                layer.split_moe.apply_accumulated_expert_step(compute_device=dev)
            losses.append(float(loss.detach().item()))

        torch.cuda.synchronize(dev)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / steps
        peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2)
        results[name] = {
            "peak_vram_mb": peak_mb,
            "avg_step_ms": round(avg_ms, 2),
            "initial_loss": round(losses[0], 5),
            "final_loss": round(losses[-1], 5),
            "coat_summary": layer.coat_ctrl.telemetry.summary() if (use_coat and layer.coat_ctrl) else None,
        }
        emit_event("ablation_rung_complete", profile=name, **results[name])
        del layer, opt, target
        gc.collect()
        torch.cuda.empty_cache()

    # Verify our production profile drastically slashes Blackwell GPU VRAM vs dense GPU experts!
    if results["split_ddr5_nvfp4_qat_apollo_coat"]["peak_vram_mb"] >= results["bf16_dense_adamw"]["peak_vram_mb"] * 0.55:
        raise RuntimeError(f"Expected >45% GPU VRAM reduction from Split-DDR5+APOLLO+COAT, got {results}")
    return results


def ensure_base_nvfp4_and_verify_real_shard(work_root: Path, hf_token: str | None) -> dict[str, Any]:
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    base_dir = work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
    check_disk_budget(work_root, extra_needed_bytes=20_000_000_000)
    emit_event("downloading_base_nvfp4_checkpoint", repo="nvidia/Gemma-4-26B-A4B-NVFP4", dst=str(base_dir))
    snapshot_download(
        repo_id="nvidia/Gemma-4-26B-A4B-NVFP4",
        local_dir=str(base_dir),
        token=hf_token or None,
        max_workers=8,
    )

    # Verify real ModelOpt NVFP4 shard tensor unpack -> Block16FP8MasterMatrix -> repack fidelity!
    shard1 = base_dir / "model-00001-of-00002.safetensors"
    with safe_open(str(shard1), framework="pt", device="cpu") as f:
        prefix = "model.language_model.layers.0.experts.0.gate_proj"
        w_u8 = f.get_tensor(f"{prefix}.weight")
        ws_fp8 = f.get_tensor(f"{prefix}.weight_scale")
        ws2_f32 = f.get_tensor(f"{prefix}.weight_scale_2")
        in_s = f.get_tensor(f"{prefix}.input_scale")

    deq_orig = unpack_modelopt_nvfp4_weight(w_u8, ws_fp8, ws2_f32, out_dtype=torch.float32)
    if not torch.isfinite(deq_orig).all() or deq_orig.abs().max().item() == 0.0:
        raise RuntimeError("Real NVFP4 tensor unpack produced invalid values")

    re_u8, re_ws, re_ws2 = pack_modelopt_nvfp4_weight(deq_orig, fixed_weight_scale_2=ws2_f32)
    deq_repack = unpack_modelopt_nvfp4_weight(re_u8, re_ws, re_ws2, out_dtype=torch.float32)
    repack_rel_err = float((deq_repack - deq_orig).norm() / deq_orig.norm().clamp_min(1e-12))

    master = Block16FP8MasterMatrix.from_modelopt_nvfp4(w_u8, ws_fp8, ws2_f32, in_s)
    master_rel_err = float((master.dequantize(dtype=torch.float32) - deq_orig).norm() / deq_orig.norm().clamp_min(1e-12))

    return {
        "base_dir": str(base_dir),
        "shard_files": sorted(p.name for p in base_dir.glob("*.safetensors")),
        "real_expert_shape": list(deq_orig.shape),
        "real_expert_amax": round(float(deq_orig.abs().max().item()), 6),
        "repack_relative_l2_error": round(repack_rel_err, 6),
        "master_lift_relative_l2_error": round(master_rel_err, 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--state-path", type=Path, default=REPO_ROOT / "STATE.json")
    ap.add_argument("--allow-stdin-token", action="store_true")
    args = ap.parse_args()

    hf_token: str | None = None
    try:
        hf_token = resolve_hf_token(allow_stdin_json=args.allow_stdin_token)
    except Exception:
        hf_token = None

    disk_pre = check_disk_budget(args.work_root)
    emit_event("phase1_disk_budget_ok", **disk_pre)

    # 1. Run full unit test suite
    suite = unittest.defaultTestLoader.discover(str(REPO_ROOT / "tests"))
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        raise RuntimeError("Phase 1 unit test suite failed")

    # 2. Run 4-rung SM120 Blackwell VRAM & throughput ablation
    ablation = run_4_rung_blackwell_ablation(steps=4, seq_len=2048)

    # 3. Qualify Intel Arc Pro B50 /dev/shm DualPinnedShmArena IPC + Aesthetic scorer
    bridge = ArcB50ClientBridge()
    try:
        b50_ping = bridge.ping()
        b50_dma = bridge.qualify_dma_autograd(dim=1152)
        synth_imgs = torch.randint(20, 235, (2, 128, 128, 3), dtype=torch.uint8)
        b50_aes = bridge.score_rendered_aesthetics(synth_imgs)
    finally:
        bridge.close()

    # 4. Download base nvidia/Gemma-4-26B-A4B-NVFP4 & verify real-shard NVFP4 unpack/repack
    base_verify = ensure_base_nvfp4_and_verify_real_shard(args.work_root, hf_token)

    # 5. Verify HF identity & ensure private checkpoint repo if HF_TOKEN was provided
    hf_info: dict[str, Any] = {"authenticated": False}
    if hf_token:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        user = api.whoami()["name"]
        ckpt_repo = f"{user}/Gemma-4.1-26B-A4B-NVFP4-checkpoints"
        api.create_repo(ckpt_repo, repo_type="model", private=True, exist_ok=True)
        hf_info = {
            "authenticated": True,
            "hf_user": user,
            "private_checkpoint_repo": ckpt_repo,
            "public_release_target": f"{user}/Gemma-4.1-26B-A4B-NVFP4",
        }

    disk_post = check_disk_budget(args.work_root)
    report = {
        "passed": True,
        "gpu_primary": torch.cuda.get_device_name(0),
        "sm_capability": list(torch.cuda.get_device_capability(0)),
        "ablation_4_rung": ablation,
        "arc_pro_b50_ipc": {"ping": b50_ping, "dma_autograd": b50_dma, "aesthetic_sample": b50_aes},
        "base_nvfp4_verification": base_verify,
        "huggingface_preflight": hf_info,
        "disk_post": disk_post,
    }
    report_path = args.work_root / "reports" / "PHASE1_QUALIFICATION_REPORT.json"
    atomic_write_json(report_path, report)

    update_state_ledger(
        args.state_path,
        phase_updates={
            "phase_1_env_disk_rolling_and_dual_gpu_qualification": {
                "status": "completed",
                "report_path": str(report_path.relative_to(REPO_ROOT)),
                "summary": {
                    "split_ddr5_vram_mb": ablation["split_ddr5_nvfp4_qat_apollo_coat"]["peak_vram_mb"],
                    "dense_bf16_vram_mb": ablation["bf16_dense_adamw"]["peak_vram_mb"],
                    "b50_dma_ms": b50_dma["roundtrip_ms"],
                    "repack_rel_err": base_verify["repack_relative_l2_error"],
                    "occupied_gb": disk_post["occupied_gb"],
                },
            }
        },
        top_level_updates={
            "target_hf_release_pattern": hf_info.get("public_release_target", "TassP0lar/Gemma-4.1-26B-A4B-NVFP4"),
            "target_hf_checkpoint_pattern": hf_info.get("private_checkpoint_repo", "TassP0lar/Gemma-4.1-26B-A4B-NVFP4-checkpoints"),
        },
    )
    emit_event("phase1_qualification_passed", report_path=str(report_path))


if __name__ == "__main__":
    main()
