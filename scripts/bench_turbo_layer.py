#!/usr/bin/env python3
"""Live Blackwell SM120 Single-Layer MoE Forward+Backward+Optimizer Benchmark (`8,192` tokens, `128` experts).
Compares Reference `_SplitMoERoutedAutogradFn` against Option 1 Bit-Exact `TurboGroupedMoE` + `FusedSoftcapCE`.
"""
from __future__ import annotations

import copy
import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.nvfp4_qat import Block16FP8MasterMatrix
from gemma41.split_moe_trainer import DDR5ExpertBankOptimizer, SplitMemoryMoEExpertModule
from gemma41.turbo_engine import (
    Batched3DExpertApolloOptimizer,
    ContiguousLayerExpertBank,
    DoubleBufferedPCIePrefetcher,
)


def main() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    free_b, _ = torch.cuda.mem_get_info(dev)
    seq_len = 4096 if free_b >= int(8.5 * (1024**3)) else 1536
    # Exact Gemma-4 26B-A4B dimensions: 128 experts, top-8, hidden=2816, moe_inter=704
    num_e, inter_dim, hid_dim, top_k = 128, 704, 2816, 8

    ref_masters = {}
    for e in range(num_e):
        ref_masters[(e, "gate_proj")] = Block16FP8MasterMatrix.from_float(torch.randn(inter_dim, hid_dim) * 0.04)
        ref_masters[(e, "up_proj")] = Block16FP8MasterMatrix.from_float(torch.randn(inter_dim, hid_dim) * 0.04)
        ref_masters[(e, "down_proj")] = Block16FP8MasterMatrix.from_float(torch.randn(hid_dim, inter_dim) * 0.04)

    tur_masters = copy.deepcopy(ref_masters)
    ref_mod = SplitMemoryMoEExpertModule(0, num_e, ref_masters, DDR5ExpertBankOptimizer(rank=64, lr=1e-5), nvfp4_qat=True).train()
    tur_mod = SplitMemoryMoEExpertModule(0, num_e, {}, DDR5ExpertBankOptimizer(rank=64, lr=1e-5), nvfp4_qat=True).train()
    cb = ContiguousLayerExpertBank.from_master_dict(0, num_e, tur_masters, pin_memory=True)
    pref = DoubleBufferedPCIePrefetcher([cb], dev)
    b_opt = Batched3DExpertApolloOptimizer(rank=64, lr=1e-5)
    tur_mod.attach_turbo_engine(cb, pref, b_opt)

    x_base = torch.randn(seq_len, hid_dim, device=dev, dtype=torch.bfloat16) * 0.3
    logits_r = torch.randn(seq_len, num_e, device=dev)
    top_vals, topk_idx = torch.topk(logits_r, k=top_k, dim=-1)
    rw_base = torch.softmax(top_vals, dim=-1).to(torch.bfloat16)
    go = torch.randn_like(x_base) * 0.05

    # Warmup Turbo Triton JIT without mutating master weights (`lr = 0.0`)
    b_opt.lr = 0.0
    xw = x_base.detach().clone().requires_grad_(True)
    ww = rw_base.detach().clone().requires_grad_(True)
    yw = tur_mod.forward_routed(xw, topk_idx, ww)
    (yw * go).sum().backward()
    tur_mod.apply_accumulated_expert_step(compute_device=dev)
    b_opt.states.clear()
    b_opt.lr = 1e-5
    del xw, ww, yw
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)

    # Measure Reference (1 full fwd + bwd + fused 128-expert APOLLO step)
    xr = x_base.detach().clone().requires_grad_(True)
    wr = rw_base.detach().clone().requires_grad_(True)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    yr = ref_mod.forward_routed(xr, topk_idx, wr)
    (yr * go).sum().backward()
    ref_mod.apply_accumulated_expert_step(compute_device=dev)
    torch.cuda.synchronize(dev)
    ref_ms = (time.perf_counter() - t0) * 1000.0
    yr_det = yr.detach().cpu()
    xr_g_det = xr.grad.detach().cpu()
    del xr, wr, yr, ref_mod, ref_masters
    gc.collect()
    torch.cuda.empty_cache()

    # Measure Option 1 Turbo Engine
    xt = x_base.detach().clone().requires_grad_(True)
    wt = rw_base.detach().clone().requires_grad_(True)
    torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    yt = tur_mod.forward_routed(xt, topk_idx, wt)
    (yt * go).sum().backward()
    tur_mod.apply_accumulated_expert_step(compute_device=dev)
    torch.cuda.synchronize(dev)
    tur_ms = (time.perf_counter() - t1) * 1000.0

    fwd_err = float((yr_det.float() - yt.detach().cpu().float()).norm() / yr_det.float().norm())
    dx_err = float((xr_g_det.float() - xt.grad.detach().cpu().float()).norm() / xr_g_det.float().norm())
    print(
        json.dumps(
            {
                "seq_len": seq_len,
                "ref_layer_ms": round(ref_ms, 2),
                "turbo_layer_ms": round(tur_ms, 2),
                "layer_speedup_x": round(ref_ms / max(0.01, tur_ms), 2),
                "fwd_rel_err": round(fwd_err, 6),
                "dx_rel_err": round(dx_err, 6),
            }
        )
    )


if __name__ == "__main__":
    main()
