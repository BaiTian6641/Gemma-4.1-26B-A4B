"""Unit & Parity Suite for RTX 5070 Ti Primary Compute Routing and SM120 Kernel Cliff Fixes.

Covers:
1. `test_nvfp4_block_verify_b1_b13_b39_b64_parity`: compacted + expert-sorted `BLOCK_M=16`
   `fused_nvfp4_eval_moe_block_verify` across `b_sz in {1, 13, 39, 64}` (exact zero out-of-shard
   contribution, `rel_err < 0.008` vs BF16 reference, and zero full-expert dequant cliff for `b_sz <= 256`).
2. `test_split_kv_gqa2_d512_block_verify_parity`: `Split-KV = 32` `D=512` (`2 x 256` sub-tile)
   `gemma41_split_kv_global_block_attn` for `B=1, H_q=16, H_kv=2, D=512, q_len=13, kv_len in {1024, 1037}`
   with both suffix-aligned `is_causal=True` and explicit 4D masks (`max_abs_diff < 1.5e-3`), plus
   `gemma41_turbo_attention_forward` dispatch guards.
3. `test_packed_ep2_dma_roundtrip_bit_exact`: single-DMA packed `CrossGpuPinnedDmaBridge.transfer_packed_ep2_inputs`
   bit-exact roundtrip for `BF16` `x`, `int64`/`int32` `top_k_indices`, and `BF16`/`FP32` `top_k_weights`
   across `b_sz in {1, 13, 64}` (aligned and unaligned sizes) with single DMA dispatch verification.
4. `test_shadow_mxfp8_lm_head_accuracy`: `ShadowMXFP8LMHead` (`cos_sim > 0.999`, `KL < 1e-3` vs BF16,
   ~2x memory reduction, and opt-in enable/disable lifecycle without mutating tied embeddings).
5. `test_5070ti_eval_cache_stash_and_loop_layer_priority`: `plan_dual_blackwell_hbm_layer_placement`
   with `loop_priority_layers=(12, 23)` + single-GPU invariance + `enable_gpu_nvfp4_eval_cache` /
   `release_gpu_nvfp4_eval_cache` bank stashing unlocking `96-104/128` experts on RTX 5070 Ti.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import types
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.full_gemma4_loader import (
    LoadedSplitGemma4Bundle,
    ShadowMXFP8LMHead,
    SplitMemoryGemma4Runtime,
    plan_dual_blackwell_hbm_layer_placement,
)
from gemma41.nvfp4_qat import (
    Block16FP8MasterMatrix,
    pack_modelopt_nvfp4_weight,
    unpack_modelopt_nvfp4_weight,
)
from gemma41.split_moe_trainer import DDR5ExpertBankOptimizer, SplitMemoryMoEExpertModule
from gemma41.turbo_engine import (
    ContiguousLayerExpertBank,
    CrossGpuPinnedDmaBridge,
    cross_gpu_transfer_packed_ep2_inputs,
    fused_nvfp4_eval_moe_block_verify,
    gemma41_split_kv_global_block_attn,
    gemma41_turbo_attention_forward,
)


def _active_test_device() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def _build_synthetic_nvfp4_bank(
    num_experts: int,
    inter_dim: int,
    hid_dim: int,
    device: torch.device,
    seed: int = 123,
) -> tuple[
    dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    dict[str, torch.Tensor],
    dict[tuple[int, str], Block16FP8MasterMatrix],
]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bank: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    bf16_ref: dict[str, torch.Tensor] = {}
    masters: dict[tuple[int, str], Block16FP8MasterMatrix] = {}

    shapes = {
        "gate_proj": (inter_dim, hid_dim),
        "up_proj": (inter_dim, hid_dim),
        "down_proj": (hid_dim, inter_dim),
    }
    for proj, (rows, cols) in shapes.items():
        u8_l, ws_l, ws2_l, deq_l = [], [], [], []
        for e in range(num_experts):
            w = torch.randn((rows, cols), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(cols))
            u8, ws_fp8, ws2 = pack_modelopt_nvfp4_weight(w)
            deq = unpack_modelopt_nvfp4_weight(u8, ws_fp8, ws2, out_dtype=torch.bfloat16)
            masters[(e, proj)] = Block16FP8MasterMatrix.from_modelopt_nvfp4(
                u8, ws_fp8, ws2, torch.tensor(1.0, dtype=torch.float32), pin_memory=False
            )
            u8_l.append(u8.to(device))
            ws_l.append(ws_fp8.to(device))
            ws2_l.append(ws2.view(1, 1).to(device))
            deq_l.append(deq.to(device))
        bank[proj] = (
            torch.stack(u8_l, dim=0).contiguous(),
            torch.stack(ws_l, dim=0).contiguous(),
            torch.stack(ws2_l, dim=0).contiguous(),
        )
        bf16_ref[proj] = torch.stack(deq_l, dim=0).contiguous()
    return bank, bf16_ref, masters


def _bf16_moe_shard_reference(
    x: torch.Tensor,
    top_k_indices: torch.Tensor,
    top_k_weights: torch.Tensor,
    bf16_weights: dict[str, torch.Tensor],
    e_start: int,
    e_count: int,
) -> torch.Tensor:
    b_sz, d_hid = x.shape
    k_top = top_k_indices.shape[1]
    out = torch.zeros((b_sz, d_hid), dtype=torch.float32, device=x.device)
    wg_all = bf16_weights["gate_proj"].float()
    wu_all = bf16_weights["up_proj"].float()
    wd_all = bf16_weights["down_proj"].float()
    xf = x.float()
    for b in range(b_sz):
        for k in range(k_top):
            e_loc = int(top_k_indices[b, k].item()) - e_start
            if 0 <= e_loc < e_count:
                g = F.linear(xf[b : b + 1], wg_all[e_loc])
                u = F.linear(xf[b : b + 1], wu_all[e_loc])
                act = F.gelu(g, approximate="tanh") * u
                y = F.linear(act, wd_all[e_loc])
                out[b : b + 1] += y * float(top_k_weights[b, k].item())
    return out.to(x.dtype)


def _fp32_sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    scaling: float | None = None,
    is_causal: bool = True,
) -> torch.Tensor:
    bsz, h_q, q_len, head_dim = q.shape
    _, h_kv, kv_len, _ = k.shape
    g_ratio = h_q // h_kv
    scale = (1.0 / math.sqrt(head_dim)) if scaling is None else float(scaling)

    qf = q.float()
    kf = k.float().repeat_interleave(g_ratio, dim=1) if g_ratio > 1 else k.float()
    vf = v.float().repeat_interleave(g_ratio, dim=1) if g_ratio > 1 else v.float()

    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if is_causal:
        qi = (kv_len - q_len) + torch.arange(q_len, device=q.device)[:, None]
        ki = torch.arange(kv_len, device=q.device)[None, :]
        scores = scores.masked_fill(ki > qi, float("-inf"))
    if attn_mask is not None:
        m = attn_mask.to(device=q.device)
        if m.ndim == 2:
            m = m.unsqueeze(0).unsqueeze(0)
        elif m.ndim == 3:
            m = m.unsqueeze(1)
        m = m[..., :q_len, :kv_len].expand(bsz, h_q, q_len, kv_len)
        if m.dtype == torch.bool:
            scores = scores.masked_fill(~m, float("-inf"))
        else:
            thresh = float(torch.finfo(m.dtype).min) * 0.5
            mf = m.float()
            scores = torch.where(mf <= thresh, torch.full_like(scores, float("-inf")), scores + mf)

    all_masked = scores.amax(dim=-1, keepdim=True) <= -1e30
    safe_scores = torch.where(all_masked, torch.zeros_like(scores), scores)
    probs = torch.softmax(safe_scores, dim=-1)
    probs = torch.where(all_masked, torch.zeros_like(probs), probs)
    return torch.matmul(probs, vf).to(q.dtype)


def test_nvfp4_block_verify_b1_b13_b39_b64_parity() -> None:
    dev = _active_test_device()
    torch.manual_seed(2026)
    num_e = 16
    e_sec = 12
    e_pri = num_e - e_sec
    inter_dim = 64
    hid_dim = 128
    k_top = 4

    bank_full, bf16_full, masters = _build_synthetic_nvfp4_bank(num_e, inter_dim, hid_dim, dev, seed=77)
    bank_sec = {p: (t[0][:e_sec], t[1][:e_sec], t[2][:e_sec]) for p, t in bank_full.items()}
    bank_pri = {p: (t[0][e_sec:], t[1][e_sec:], t[2][e_sec:]) for p, t in bank_full.items()}
    bf16_sec = {p: w[:e_sec] for p, w in bf16_full.items()}
    bf16_pri = {p: w[e_sec:] for p, w in bf16_full.items()}

    opt = DDR5ExpertBankOptimizer(rank=8, lr=1e-4)
    mod = SplitMemoryMoEExpertModule(0, num_e, masters, opt, nvfp4_qat=True)
    mod.eval()
    mod.gpu_nvfp4_3d_bank = bank_full

    # Monkeypatch `_gather_3d_eval_weights` so ANY fallback to the old full-expert BF16 dequant cliff fails immediately!
    def _forbidden_gather(*args, **kwargs):
        raise AssertionError("Full-expert BF16 dequant cliff (`_gather_3d_eval_weights`) must NOT run for b_sz <= 256!")

    mod._gather_3d_eval_weights = _forbidden_gather  # type: ignore[method-assign]

    for b_sz in (1, 13, 39, 64):
        x = torch.randn((b_sz, hid_dim), device=dev, dtype=torch.bfloat16)
        logits = torch.randn((b_sz, num_e), device=dev, dtype=torch.float32)
        top_w, top_i = torch.topk(logits, k=k_top, dim=-1)
        top_w = torch.softmax(top_w, dim=-1).to(torch.bfloat16)

        # 1. Direct shard parity on BOTH secondary (`0..e_sec`) and primary (`e_sec..num_e`) shards
        out_sec = fused_nvfp4_eval_moe_block_verify(
            x, top_i, top_w, bank=bank_sec, e_start=0, e_count=e_sec
        )
        ref_sec = _bf16_moe_shard_reference(x, top_i, top_w, bf16_sec, e_start=0, e_count=e_sec)
        rel_sec = float((out_sec.float() - ref_sec.float()).norm() / ref_sec.float().norm().clamp_min(1e-6))
        assert rel_sec < 0.008, f"b_sz={b_sz} sec shard rel_err={rel_sec:.5f} >= 0.008"

        out_pri = fused_nvfp4_eval_moe_block_verify(
            x, top_i, top_w, bank=bank_pri, e_start=e_sec, e_count=e_pri
        )
        ref_pri = _bf16_moe_shard_reference(x, top_i, top_w, bf16_pri, e_start=e_sec, e_count=e_pri)
        rel_pri = float((out_pri.float() - ref_pri.float()).norm() / ref_pri.float().norm().clamp_min(1e-6))
        assert rel_pri < 0.008, f"b_sz={b_sz} pri shard rel_err={rel_pri:.5f} >= 0.008"

        # 2. Full module `_eval_shard_forward` parity & confirmation that `_gather_3d_eval_weights` is NEVER called
        out_mod = mod._eval_shard_forward(x, top_i, top_w, bank=bank_full, e_start=0, e_count=num_e)
        ref_full = _bf16_moe_shard_reference(x, top_i, top_w, bf16_full, e_start=0, e_count=num_e)
        rel_full = float((out_mod.float() - ref_full.float()).norm() / ref_full.float().norm().clamp_min(1e-6))
        assert rel_full < 0.008, f"b_sz={b_sz} full shard rel_err={rel_full:.5f} >= 0.008"

        # Sum of disjoint EP=2 shards matches full shard within BF16 tolerance
        shard_sum = (out_sec.float() + out_pri.float()).to(torch.bfloat16)
        rel_sum = float((shard_sum.float() - ref_full.float()).norm() / ref_full.float().norm().clamp_min(1e-6))
        assert rel_sum < 0.008, f"b_sz={b_sz} EP=2 shard sum rel_err={rel_sum:.5f} >= 0.008"

    # 3. Verify 100% out-of-shard routing produces exact zero contribution
    x_oos = torch.randn((13, hid_dim), device=dev, dtype=torch.bfloat16)
    idx_oos = torch.zeros((13, k_top), device=dev, dtype=torch.int64)  # all route to expert 0 (< e_sec=12)
    w_oos = torch.full((13, k_top), 0.25, device=dev, dtype=torch.bfloat16)
    out_oos = fused_nvfp4_eval_moe_block_verify(
        x_oos, idx_oos, w_oos, bank=bank_pri, e_start=e_sec, e_count=e_pri
    )
    assert float(out_oos.abs().max().item()) == 0.0, "Out-of-shard tokens must contribute exact 0.0"


def test_split_kv_gqa2_d512_block_verify_parity() -> None:
    dev = _active_test_device()
    torch.manual_seed(31415)
    bsz, h_q, h_kv, head_dim, q_len = 1, 16, 2, 512, 13
    scale = 1.0 / math.sqrt(head_dim)

    for kv_len in (1024, 1037):
        q = torch.randn((bsz, h_q, q_len, head_dim), device=dev, dtype=torch.bfloat16) * 0.4
        k = torch.randn((bsz, h_kv, kv_len, head_dim), device=dev, dtype=torch.bfloat16) * 0.4
        v = torch.randn((bsz, h_kv, kv_len, head_dim), device=dev, dtype=torch.bfloat16) * 0.4

        # 1. Suffix-aligned `is_causal=True` (`q_len < kv_len`)
        out_causal = gemma41_split_kv_global_block_attn(
            q, k, v, attn_mask=None, scaling=scale, is_causal=True, split_k=32
        )
        ref_causal = _fp32_sdpa_reference(q, k, v, attn_mask=None, scaling=scale, is_causal=True)
        diff_causal = float((out_causal.float() - ref_causal.float()).abs().max().item())
        assert not torch.isnan(out_causal).any().item()
        assert diff_causal < 1.5e-3, f"kv_len={kv_len} causal max_abs_diff={diff_causal:.6f} >= 1.5e-3"

        # 2. Explicit 4D additive float mask with left-padding (masks entire early split partitions!) + causal suffix
        qi = (kv_len - q_len) + torch.arange(q_len, device=dev)[:, None]
        ki = torch.arange(kv_len, device=dev)[None, :]
        left_pad = 73
        valid_bool = (ki <= qi) & (ki >= left_pad)
        mask_bool_4d = valid_bool.view(1, 1, q_len, kv_len)
        mask_add_4d = torch.where(
            mask_bool_4d,
            torch.zeros((1, 1, q_len, kv_len), device=dev, dtype=torch.bfloat16),
            torch.full((1, 1, q_len, kv_len), torch.finfo(torch.bfloat16).min, device=dev, dtype=torch.bfloat16),
        )

        out_add = gemma41_split_kv_global_block_attn(
            q, k, v, attn_mask=mask_add_4d, scaling=scale, is_causal=False, split_k=32
        )
        ref_add = _fp32_sdpa_reference(q, k, v, attn_mask=mask_add_4d, scaling=scale, is_causal=False)
        diff_add = float((out_add.float() - ref_add.float()).abs().max().item())
        assert not torch.isnan(out_add).any().item()
        assert diff_add < 1.5e-3, f"kv_len={kv_len} 4D additive mask max_abs_diff={diff_add:.6f} >= 1.5e-3"

        out_bool = gemma41_split_kv_global_block_attn(
            q, k, v, attn_mask=mask_bool_4d, scaling=scale, is_causal=False, split_k=32
        )
        diff_bool = float((out_bool.float() - ref_add.float()).abs().max().item())
        assert diff_bool < 1.5e-3, f"kv_len={kv_len} 4D bool mask max_abs_diff={diff_bool:.6f} >= 1.5e-3"

    # 3. Verify `gemma41_turbo_attention_forward` dispatch guards:
    #    - Triggers Split-KV in `eval()` for `2 <= q_len <= 32, D=512, H_kv <= 4, kv_len >= 512`
    #    - Leaves training mode and `D=256` sliding layers untouched!
    dummy_mod = nn.Module()
    dummy_mod.is_causal = True
    dummy_mod.eval()
    q_ev = torch.randn((1, 16, 13, 512), device=dev, dtype=torch.bfloat16) * 0.4
    k_ev = torch.randn((1, 2, 512, 512), device=dev, dtype=torch.bfloat16) * 0.4
    v_ev = torch.randn((1, 2, 512, 512), device=dev, dtype=torch.bfloat16) * 0.4

    with mock.patch(
        "gemma41.turbo_engine.gemma41_split_kv_global_block_attn",
        wraps=gemma41_split_kv_global_block_attn,
    ) as spy_split:
        out_turbo, attn_w = gemma41_turbo_attention_forward(
            dummy_mod, q_ev, k_ev, v_ev, None, dropout=0.0, scaling=scale, sliding_window=None
        )
        assert spy_split.call_count == 1
        assert attn_w is None
        assert tuple(out_turbo.shape) == (1, 13, 16, 512)
        ref_ev = _fp32_sdpa_reference(q_ev, k_ev, v_ev, scaling=scale, is_causal=True).transpose(1, 2)
        assert float((out_turbo.float() - ref_ev.float()).abs().max().item()) < 1.5e-3

        # Sliding layer (`D=256`) and training mode must NEVER hit `gemma41_split_kv_global_block_attn`
        spy_split.reset_mock()
        dummy_mod.train()
        fake_sdpa = mock.MagicMock(return_value=(torch.zeros((1, 13, 16, 512), device=dev, dtype=torch.bfloat16), None))
        try:
            import transformers.modeling_utils  # noqa: F401
            patch_ctx = mock.patch.dict("transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS", {"sdpa": fake_sdpa})
        except Exception:
            fake_tf = types.ModuleType("transformers")
            fake_mu = types.ModuleType("transformers.modeling_utils")
            fake_mu.ALL_ATTENTION_FUNCTIONS = {"sdpa": fake_sdpa}  # type: ignore[attr-defined]
            fake_tf.modeling_utils = fake_mu  # type: ignore[attr-defined]
            patch_ctx = mock.patch.dict(sys.modules, {"transformers": fake_tf, "transformers.modeling_utils": fake_mu})

        with patch_ctx:
            gemma41_turbo_attention_forward(
                dummy_mod, q_ev, k_ev, v_ev, None, dropout=0.0, scaling=scale, sliding_window=None
            )
            assert spy_split.call_count == 0
            assert fake_sdpa.call_count == 1

            # Also confirm sliding layer (`D=256`) in `eval()` never hits `gemma41_split_kv_global_block_attn`
            dummy_mod.eval()
            q_sl = torch.randn((1, 16, 13, 256), device=dev, dtype=torch.bfloat16) * 0.4
            k_sl = torch.randn((1, 4, 512, 256), device=dev, dtype=torch.bfloat16) * 0.4
            v_sl = torch.randn((1, 4, 512, 256), device=dev, dtype=torch.bfloat16) * 0.4
            gemma41_turbo_attention_forward(
                dummy_mod, q_sl, k_sl, v_sl, None, dropout=0.0, scaling=1.0 / 16.0, sliding_window=1024
            )
            assert spy_split.call_count == 0
            assert fake_sdpa.call_count == 2


def test_packed_ep2_dma_roundtrip_bit_exact() -> None:
    dev = _active_test_device()
    dst_dev = torch.device("cuda:1") if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else dev
    bridge = CrossGpuPinnedDmaBridge()
    torch.manual_seed(99)

    for b_sz in (1, 13, 64):
        for k_top in (3, 8):  # tests BOTH unaligned (k_top=3) and 16-byte-aligned (k_top=8) packed payloads
            for idx_dtype in (torch.int64, torch.int32):
                for w_dtype in (torch.bfloat16, torch.float32):
                    x = torch.randn((b_sz, 2816), device=dev, dtype=torch.bfloat16)
                    top_i = torch.randint(0, 128, (b_sz, k_top), device=dev, dtype=idx_dtype)
                    top_w = torch.randn((b_sz, k_top), device=dev, dtype=w_dtype)

                    with mock.patch.object(bridge, "transfer_no_grad", wraps=bridge.transfer_no_grad) as spy_dma:
                        x_out, i_out, w_out = bridge.transfer_packed_ep2_inputs(x, top_i, top_w, dst_dev)
                        assert spy_dma.call_count == 1, f"Expected 1 packed DMA, got {spy_dma.call_count}"

                    assert x_out.device == dst_dev and i_out.device == dst_dev and w_out.device == dst_dev
                    assert x_out.dtype == x.dtype and i_out.dtype == top_i.dtype and w_out.dtype == top_w.dtype
                    assert tuple(x_out.shape) == tuple(x.shape)
                    assert tuple(i_out.shape) == tuple(top_i.shape)
                    assert tuple(w_out.shape) == tuple(top_w.shape)
                    assert torch.equal(x_out.to(dev), x), f"Bit mismatch in x for b_sz={b_sz}, k_top={k_top}"
                    assert torch.equal(i_out.to(dev), top_i), f"Bit mismatch in idx for b_sz={b_sz}, dt={idx_dtype}"
                    assert torch.equal(w_out.to(dev), top_w), f"Bit mismatch in w for b_sz={b_sz}, dt={w_dtype}"

    # Verify global convenience wrapper with non-contiguous input slice
    x_nc = torch.randn((26, 2816), device=dev, dtype=torch.bfloat16)[::2]
    assert not x_nc.is_contiguous()
    i_nc = torch.randint(0, 128, (13, 8), device=dev, dtype=torch.int64)
    w_nc = torch.randn((13, 8), device=dev, dtype=torch.bfloat16)
    xo, io, wo = cross_gpu_transfer_packed_ep2_inputs(x_nc, i_nc, w_nc, dst_dev)
    assert torch.equal(xo.to(dev), x_nc)
    assert torch.equal(io.to(dev), i_nc)
    assert torch.equal(wo.to(dev), w_nc)


def test_shadow_mxfp8_lm_head_accuracy() -> None:
    dev = _active_test_device()
    sec_dev = torch.device("cuda:1") if (torch.cuda.is_available() and torch.cuda.device_count() >= 2) else dev
    torch.manual_seed(4242)

    vocab_size = 4096
    hidden_size = 512  # multiple of 32 -> MXFP8 block-32 UE8M0
    bf16_linear = nn.Linear(hidden_size, vocab_size, bias=False, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        bf16_linear.weight.normal_(0.0, 1.0 / math.sqrt(hidden_size))

    shadow = ShadowMXFP8LMHead(bf16_linear.weight, target_device=sec_dev, chunk_rows=1024)
    assert shadow.use_mxfp8_block32 is True
    bf16_bytes = bf16_linear.weight.numel() * bf16_linear.weight.element_size()
    # MXFP8 block-32 is 1 + 1/32 = 1.03125 B/param vs 2.0 B/param BF16 (~51.6% of BF16!)
    assert shadow.nbytes < int(bf16_bytes * 0.55)

    x = torch.randn((1, 13, hidden_size), device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_logits = bf16_linear(x)
        q_logits = shadow(x)

    assert q_logits.device == x.device
    assert q_logits.dtype == x.dtype
    assert tuple(q_logits.shape) == tuple(ref_logits.shape)

    cos_sim = float(F.cosine_similarity(ref_logits.float().reshape(-1, vocab_size), q_logits.float().reshape(-1, vocab_size), dim=-1).mean().item())
    p_ref = F.softmax(ref_logits.float(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
    log_p_q = F.log_softmax(q_logits.float(), dim=-1)
    kl_div = float((p_ref * (log_p_ref - log_p_q)).sum(dim=-1).mean().item())
    assert cos_sim > 0.999, f"ShadowMXFP8LMHead cos_sim={cos_sim:.6f} <= 0.999"
    assert kl_div < 1e-3, f"ShadowMXFP8LMHead KL={kl_div:.6e} >= 1e-3"

    # Also test rowwise FP8 fallback (`H % 32 != 0`)
    lin_odd = nn.Linear(40, 256, bias=True, device=dev, dtype=torch.bfloat16)
    shadow_odd = ShadowMXFP8LMHead(lin_odd.weight, target_device=sec_dev, bias=lin_odd.bias)
    assert shadow_odd.use_mxfp8_block32 is False
    x_odd = torch.randn((4, 40), device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_odd = lin_odd(x_odd)
        q_odd = shadow_odd(x_odd)
    cos_odd = float(F.cosine_similarity(ref_odd.float(), q_odd.float(), dim=-1).mean().item())
    assert cos_odd > 0.999

    # Verify opt-in lifecycle on `SplitMemoryGemma4Runtime` (`LoadedSplitGemma4Bundle`) preserves tied weights!
    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = bf16_linear

    mini_model = _MiniModel()
    orig_w_clone = mini_model.lm_head.weight.detach().clone()
    bundle = SplitMemoryGemma4Runtime(
        model=mini_model,  # type: ignore[arg-type]
        tokenizer=None,
        processor=None,
        expert_modules=[],
        expert_opt=DDR5ExpertBankOptimizer(),
        coat_ctrl=None,
        base_dir=Path("."),
        primary_device=dev,
        secondary_device=sec_dev,
    )
    installed = bundle.enable_shadow_mxfp8_lm_head(device=sec_dev, chunk_rows=1024)
    assert mini_model.lm_head is installed
    bundle.disable_shadow_mxfp8_lm_head()
    assert mini_model.lm_head is bf16_linear
    assert torch.equal(mini_model.lm_head.weight, orig_w_clone)


def test_5070ti_eval_cache_stash_and_loop_layer_priority() -> None:
    # 1. Verify Dual-Blackwell (`23.89 GiB RTX PRO 4000` + `15.9 GiB RTX 5070 Ti`) loop-priority placement:
    #    - `sec_dev` gets 10 HBM banks, ALL 10 inside middle loop `L12..L23` (ZERO wasted on frozen `L0..L5`!)
    #    - `pri_dev` gets remaining 2 loop layers (`21, 23`) + deep layers (`L24..L29`), so 12/12 loop layers are HBM-resident!
    sec_set, pri_set = plan_dual_blackwell_hbm_layer_placement(
        30,
        has_secondary_gpu=True,
        primary_vram_gib=23.89,
        secondary_vram_gib=15.9,
        hbm_resident_layers="auto",
        loop_priority_layers=(12, 23),
    )
    assert len(sec_set) == 10, f"Expected 10 banks on 16GB RTX 5070 Ti, got {len(sec_set)}"
    assert sec_set.issubset(set(range(12, 24))), f"sec_dev should prioritize L12..L23, got {sorted(sec_set)}"
    assert set(range(12, 24)).issubset(sec_set | pri_set), "All 12 middle loop layers must stay HBM-resident!"
    assert sec_set.isdisjoint(set(range(0, 6))), "Frozen early layers L0..L5 must not consume 5070 Ti HBM!"

    # Verify single-GPU placement is 100% unchanged (G4 96GB, H100 80GB, A100 40GB, single 24GB)
    for vram, expected_pri in ((96.0, 30), (80.0, 30), (40.0, 18), (24.0, 0)):
        s_s, p_s = plan_dual_blackwell_hbm_layer_placement(
            30,
            has_secondary_gpu=False,
            primary_vram_gib=vram,
            secondary_vram_gib=0.0,
            hbm_resident_layers="auto",
            loop_priority_layers=(12, 23),
        )
        assert s_s == set()
        assert p_s == set(range(expected_pri))

    # 2. Verify `ContiguousLayerExpertBank` stash/restore + `enable_gpu_nvfp4_eval_cache` unlocking `96-104/128` experts!
    #    Simulate a 2-layer Dual-Blackwell bundle where `sec_dev` starts with permanent FP8 training banks consuming 8.9 GiB,
    #    and `torch.cuda.mem_get_info(sec_dev)` frees 8.9 GiB ONLY AFTER those banks are stashed!
    pri_dev = torch.device("cuda:0")
    sec_dev = torch.device("cuda:1")
    num_e = 128
    inter_dim = 704
    hid_dim = 2816

    class _FakeResidentBank:
        """Lightweight stand-in mimicking a `ContiguousLayerExpertBank` resident on `cuda:1` or `cuda:0`."""

        def __init__(self, layer_idx: int, initial_dev: torch.device) -> None:
            self.layer_idx = layer_idx
            self._dev = initial_dev
            # Minimal shape metadata matching Gemma 4 26B (`gu_q_fp8` shape `[128, 1408, 2816]`)
            self.gu_q_fp8 = types.SimpleNamespace(shape=(num_e, inter_dim * 2, hid_dim), device=initial_dev)
            self.offloaded_count = 0
            self.restored_devices: list[torch.device] = []

        @property
        def resident_device(self) -> torch.device:
            return self._dev

        def offload_to_cpu_pinned(self, *, pin_memory: bool = True) -> torch.device:
            orig = self._dev
            self._dev = torch.device("cpu")
            self.gu_q_fp8.device = self._dev
            self.offloaded_count += 1
            return orig

        def restore_to_device(self, device: torch.device | str) -> torch.device:
            tgt = torch.device(device)
            self._dev = tgt
            self.gu_q_fp8.device = tgt
            self.restored_devices.append(tgt)
            return tgt

        def to_master_dict_views(self) -> dict:
            return {("sentinel", self._dev.type): self._dev}

    class _FakeExpertModule:
        def __init__(self, layer_idx: int, bank: _FakeResidentBank, train_dev: torch.device) -> None:
            self.layer_idx = layer_idx
            self.num_experts = num_e
            self.contiguous_bank = bank
            self.masters = bank.to_master_dict_views()
            self.expert_compute_device = train_dev
            self._train_expert_device = train_dev
            self.built_ep2_sec_experts: int | None = None
            self.released = False

        def build_gpu_nvfp4_eval_cache_ep2(self, pri_d: torch.device, sec_d: torch.device, *, sec_experts: int) -> tuple[int, int]:
            self.built_ep2_sec_experts = sec_experts
            return int((num_e - sec_experts) * 3_345_420), int(sec_experts * 3_345_420)

        def build_gpu_nvfp4_eval_cache(self, d: torch.device) -> int:
            return int(num_e * 3_345_420)

        def release_gpu_nvfp4_eval_cache(self) -> None:
            self.released = True

    # 30 layers: 10 resident on `sec_dev` (`RTX 5070 Ti`), 5 on `pri_dev` (`RTX PRO 4000`), 15 on CPU DDR5
    fake_mods: list[_FakeExpertModule] = []
    for li in range(30):
        if li in sec_set:
            b = _FakeResidentBank(li, sec_dev)
            fake_mods.append(_FakeExpertModule(li, b, sec_dev))
        elif li in pri_set:
            b = _FakeResidentBank(li, pri_dev)
            fake_mods.append(_FakeExpertModule(li, b, pri_dev))
        else:
            b = _FakeResidentBank(li, torch.device("cpu"))
            fake_mods.append(_FakeExpertModule(li, b, pri_dev))

    def _mock_mem_get_info(d: torch.device) -> tuple[int, int]:
        gib = 1024**3
        if d == sec_dev:
            # Before stashing: 10 banks * 0.89 GiB = 8.9 GiB occupied -> only 6.7 GiB free (would starve to ~44/128!)
            # After stashing all 10 `sec_dev` banks to DDR5: 15.6 GiB free -> unlocks 104/128!
            resident_sec = sum(1 for m in fake_mods if m.contiguous_bank.resident_device == sec_dev)
            free_b = int((15.6 - resident_sec * 0.89) * gib)
            return free_b, int(16.0 * gib)
        resident_pri = sum(1 for m in fake_mods if m.contiguous_bank.resident_device == pri_dev)
        free_b = int((18.5 - resident_pri * 0.89) * gib)
        return free_b, int(23.89 * gib)

    dummy_model = nn.Linear(8, 8)
    bundle = LoadedSplitGemma4Bundle(
        model=dummy_model,  # type: ignore[arg-type]
        tokenizer=None,
        processor=None,
        expert_modules=fake_mods,  # type: ignore[arg-type]
        expert_opt=DDR5ExpertBankOptimizer(),
        coat_ctrl=None,
        base_dir=Path("."),
        primary_device=pri_dev,
        secondary_device=sec_dev,
    )

    with (
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.empty_cache"),
        mock.patch("torch.cuda.mem_get_info", side_effect=_mock_mem_get_info),
        mock.patch("torch.cuda.memory_allocated", return_value=0),
    ):
        bundle.enable_gpu_nvfp4_eval_cache(max_layers=30)

        # All 10 `sec_dev` + 5 `pri_dev` FP8 training banks must be stashed to CPU before probing VRAM!
        assert len(bundle._stashed_hbm_banks) == 15
        for m in fake_mods:
            assert m.contiguous_bank.resident_device == torch.device("cpu")
            assert ("sentinel", "cpu") in m.masters
            assert m.built_ep2_sec_experts is not None
            assert 96 <= m.built_ep2_sec_experts <= 104, (
                f"Expected 96-104/128 experts on RTX 5070 Ti after stashing, got {m.built_ep2_sec_experts}"
            )

        # Release eval cache and confirm EVERY stashed bank is restored to its exact original training device!
        bundle.release_gpu_nvfp4_eval_cache()
        assert len(bundle._stashed_hbm_banks) == 0
        for m in fake_mods:
            assert m.released is True
            if m.layer_idx in sec_set:
                assert m.contiguous_bank.resident_device == sec_dev
                assert m.expert_compute_device == sec_dev
                assert ("sentinel", "cuda") in m.masters
            elif m.layer_idx in pri_set:
                assert m.contiguous_bank.resident_device == pri_dev
                assert m.expert_compute_device == pri_dev
            else:
                assert m.contiguous_bank.resident_device == torch.device("cpu")
                assert m.expert_compute_device == pri_dev

    # 3. Also test real `ContiguousLayerExpertBank.offload_to_cpu_pinned()` & `restore_to_device()` on active device
    real_dev = _active_test_device()
    real_bank = ContiguousLayerExpertBank.allocate_empty(
        12, num_experts=4, inter_dim=32, hid_dim=64, pin_memory=False, resident_device=real_dev
    )
    real_bank.gu_scale_f32.fill_(1.25)
    real_bank.dn_scale_f32.fill_(2.50)
    orig_d = real_bank.offload_to_cpu_pinned(pin_memory=False)
    assert orig_d == real_dev
    assert real_bank.resident_device == torch.device("cpu")
    assert torch.allclose(real_bank.gu_scale_f32, torch.full_like(real_bank.gu_scale_f32, 1.25))
    restored_d = real_bank.restore_to_device(real_dev)
    assert restored_d == real_dev
    assert real_bank.resident_device == real_dev
    assert torch.allclose(real_bank.dn_scale_f32.cpu(), torch.full((4, 64, 2), 2.50))


if __name__ == "__main__":
    test_nvfp4_block_verify_b1_b13_b39_b64_parity()
    test_split_kv_gqa2_d512_block_verify_parity()
    test_packed_ep2_dma_roundtrip_bit_exact()
    test_shadow_mxfp8_lm_head_accuracy()
    test_5070ti_eval_cache_stash_and_loop_layer_priority()
    print("ALL_5_SM120_5070TI_TESTS_PASSED")
