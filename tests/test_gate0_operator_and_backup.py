"""Gate 0 Acceptance Test Suite: Operator Consistency, Microbatch MoE Sync, & Ping-Pong Backup Safety.

Verifies all mandatory Gate 0 zero-compromise assertions:
1. Packed 2-segment forward pass (`build_turbo_packed_attention_mapping` + `gemma41_turbo` across both
   `sliding_attention` and `full_attention` Gemma-4 layers): mutating Segment 1 tokens produces
   `max_abs_diff == 0.0` on Segment 2 logits (strict zero cross-document leakage, both with and
   without non-reentrant gradient checkpointing).
2. `grad_accum = 4` microbatch accumulation:
   - Expert master banks (`gu_q_fp8`, `gu_scale_f32`, `dn_q_fp8`, `dn_scale_f32`) stay 100% byte-identical
     after microbatches 1, 2, 3 (and after microbatch 4 backward prior to `opt.step()`).
   - `Batched3DExpertApolloOptimizer` uses `proj_side = "left"` when `rows >= cols` (`[E, 2816, 704]` ->
     `(E, rank, 704)`) and `"right"` when `rows < cols` (`[E, 1408, 2816]` -> `(E, 1408, rank)`).
   - Backbone (`ApolloMergedOptimizer`) and routed experts (`Batched3DExpertApolloOptimizer` &
     `DDR5ExpertBankOptimizer`) share a unified global gradient norm (`extra_grad_sq_norm`) and obey
     the exact same `clip_coef` WITHOUT `channel_scale` canceling `clip_coef`.
3. Dual-Repo Ping-Pong HF Checkpoint Backup (`PingPongHFCheckpointManager`):
   - Upload crash or SHA-256 / byte-size mismatch on `standby_repo` NEVER deletes or corrupts `live_repo`.
   - `live_repo` is pruned ONLY AFTER `standby_repo` passes 100% SHA-256 and byte-size verification.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import sys
import tempfile

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.apollo_optimizer import ApolloMergedOptimizer
from gemma41.common import sha256_file
from gemma41.nvfp4_qat import Block16FP8MasterMatrix
from gemma41.rolling_shuffle import PingPongHFCheckpointManager, pack_tokenized_samples_mask_isolated
from gemma41.split_moe_trainer import DDR5ExpertBankOptimizer, SplitMemoryMoEExpertModule
from gemma41.turbo_engine import (
    Batched3DExpertApolloOptimizer,
    ContiguousLayerExpertBank,
    DoubleBufferedPCIePrefetcher,
    build_turbo_packed_attention_mapping,
    register_gemma41_turbo_attention,
)


def _select_device() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def test_gate0_packed_2segment_zero_cross_document_leakage() -> None:
    """Mutating Segment 1 tokens in a 2-segment packed sequence MUST leave Segment 2 logits strictly identical (`max_abs_diff == 0.0`)."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

    dev = _select_device()
    torch.manual_seed(41026)
    register_gemma41_turbo_attention()

    # Build a real 2-layer Gemma-4 Text backbone with BOTH `sliding_attention` and `full_attention`!
    cfg = Gemma4TextConfig(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=32,
        global_head_dim=64,
        sliding_window=64,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=False,
        hidden_size_per_layer_input=0,
        use_cache=False,
    )
    cfg._attn_implementation = "gemma41_turbo"
    model = Gemma4TextModel(cfg).to(device=dev, dtype=torch.float32).eval()
    lm_head = nn.Linear(128, 512, bias=False).to(device=dev, dtype=torch.float32)

    seg1_len = 128
    seg2_len = 128
    seq_len = 256  # Multiple of 128 so SM120 FlexAttention block_mask is ALSO exercised on CUDA!
    s1_orig = torch.randint(5, 250, (seg1_len,), dtype=torch.long).tolist()
    s1_mut = [(t + 137) % 240 + 5 for t in s1_orig]
    s2_fixed = torch.randint(255, 500, (seg2_len,), dtype=torch.long).tolist()

    packed_a = pack_tokenized_samples_mask_isolated(
        [
            {"sample_id": "doc_a", "domain": "swe", "input_ids": s1_orig, "labels": s1_orig},
            {"sample_id": "doc_b", "domain": "hdl", "input_ids": s2_fixed, "labels": s2_fixed},
        ],
        max_seq_len=seq_len,
    )[0]
    # Locate exact slice where `doc_b` landed after post-pack bin build
    seg_ids = packed_a["segment_ids"]
    # Construct deterministic ordered `[seg 1 = doc_a (128), seg 2 = doc_b (128)]` so Segment 2 follows Segment 1 causally!
    ids_a = torch.tensor([s1_orig + s2_fixed], dtype=torch.long, device=dev)
    ids_b = torch.tensor([s1_mut + s2_fixed], dtype=torch.long, device=dev)
    assert not torch.equal(ids_a[:, :seg1_len], ids_b[:, :seg1_len])
    assert torch.equal(ids_a[:, seg1_len:], ids_b[:, seg1_len:])

    pos_ids = torch.tensor([list(range(seg1_len)) + list(range(seg2_len))], dtype=torch.long, device=dev)
    ordered_seg = [1] * seg1_len + [2] * seg2_len

    # 1. Prove old flattened `(seg > 0).long()` mask DOES leak Segment 1 into Segment 2:
    with torch.no_grad():
        flat_mask = (torch.tensor([ordered_seg], dtype=torch.long, device=dev) > 0).long()
        leak_a = lm_head(model(input_ids=ids_a, attention_mask=flat_mask, position_ids=pos_ids).last_hidden_state)
        leak_b = lm_head(model(input_ids=ids_b, attention_mask=flat_mask, position_ids=pos_ids).last_hidden_state)
        buggy_leak_diff = float((leak_a[:, seg1_len:] - leak_b[:, seg1_len:]).abs().max().item())
        assert buggy_leak_diff > 1e-3, f"Sanity check failed: flat mask expected leakage > 1e-3, got {buggy_leak_diff}"

    # 2. Assert `build_turbo_packed_attention_mapping` achieves STRICT `max_abs_diff == 0.0` on Segment 2!
    attn_map = build_turbo_packed_attention_mapping(ordered_seg, sliding_window=64, device=dev)
    with torch.no_grad():
        out_a = lm_head(model(input_ids=ids_a, attention_mask=attn_map, position_ids=pos_ids).last_hidden_state)
        out_b = lm_head(model(input_ids=ids_b, attention_mask=attn_map, position_ids=pos_ids).last_hidden_state)
    seg2_max_abs_diff = float((out_a[:, seg1_len:] - out_b[:, seg1_len:]).abs().max().item())
    assert seg2_max_abs_diff == 0.0, f"Segment 2 logits leaked! max_abs_diff={seg2_max_abs_diff} != 0.0"

    # 3. Also verify under `gradient_checkpointing_enable(use_reentrant=False)` training mode!
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    out_ckpt_a = lm_head(model(input_ids=ids_a, attention_mask=attn_map, position_ids=pos_ids).last_hidden_state)
    out_ckpt_b = lm_head(model(input_ids=ids_b, attention_mask=attn_map, position_ids=pos_ids).last_hidden_state)
    ckpt_seg2_diff = float((out_ckpt_a[:, seg1_len:] - out_ckpt_b[:, seg1_len:]).abs().max().item())
    assert ckpt_seg2_diff == 0.0, f"Checkpointed Segment 2 logits leaked! max_abs_diff={ckpt_seg2_diff} != 0.0"
    print(
        f"[Gate0-1 PASS] device={dev} | buggy_flat_mask_leak={buggy_leak_diff:.6f} -> "
        f"turbo_packed_seg2_max_abs_diff={seg2_max_abs_diff:.1f} | ckpt_seg2_max_abs_diff={ckpt_seg2_diff:.1f}"
    )


def test_gate0_grad_accum4_byte_identical_hold_proj_side_and_unified_clip_coef() -> None:
    """`grad_accum=4`: expert `q_fp8 / scale_f32` MUST stay byte-identical across microbatches 1..3,
    `proj_side` MUST compress larger dim (`rows >= cols` -> `left`), and backbone + experts MUST obey unified `clip_coef`.
    """
    dev = _select_device()
    torch.manual_seed(2026)

    # 1. Verify APOLLO `proj_side = "left" if rows >= cols else "right"` on true Gemma-4 aspect ratios!
    b_opt_shape = Batched3DExpertApolloOptimizer(rank=64, lr=1e-4)
    # `down_proj` aspect `[E, 2816, 704]` (`rows=2816 >= cols=704` -> `left` -> `(E, 64, 704)`)
    e_cnt = 4
    dn_q_dummy = torch.zeros((e_cnt, 2816, 704), dtype=torch.float8_e4m3fn, device=dev)
    dn_s_dummy = torch.ones((e_cnt, 2816, 704 // 16), dtype=torch.float32, device=dev)
    dn_g_dummy = torch.randn((e_cnt, 2816, 704), dtype=torch.bfloat16, device=dev) * 0.02
    b_opt_shape.update_3d_bank(
        layer_idx=0,
        proj_kind="down",
        q_fp8_cpu=dn_q_dummy,
        scale_f32_cpu=dn_s_dummy,
        q_fp8_gpu_cur=dn_q_dummy.clone(),
        scale_f32_gpu_cur=dn_s_dummy.clone(),
        grad_3d_gpu=dn_g_dummy,
    )
    dn_m_shape = tuple(b_opt_shape.states[(0, "down")].exp_avg_fp8["shape"])
    assert dn_m_shape == (e_cnt, 64, 704), f"Expected down moment shape {(e_cnt, 64, 704)}, got {dn_m_shape}"

    # `gate_up` aspect `[E, 1408, 2816]` (`rows=1408 < cols=2816` -> `right` -> `(E, 1408, 64)`)
    gu_q_dummy = torch.zeros((e_cnt, 1408, 2816), dtype=torch.float8_e4m3fn, device=dev)
    gu_s_dummy = torch.ones((e_cnt, 1408, 2816 // 16), dtype=torch.float32, device=dev)
    gu_g_dummy = torch.randn((e_cnt, 1408, 2816), dtype=torch.bfloat16, device=dev) * 0.02
    b_opt_shape.update_3d_bank(
        layer_idx=0,
        proj_kind="gate_up",
        q_fp8_cpu=gu_q_dummy,
        scale_f32_cpu=gu_s_dummy,
        q_fp8_gpu_cur=gu_q_dummy.clone(),
        scale_f32_gpu_cur=gu_s_dummy.clone(),
        grad_3d_gpu=gu_g_dummy,
    )
    gu_m_shape = tuple(b_opt_shape.states[(0, "gate_up")].exp_avg_fp8["shape"])
    assert gu_m_shape == (e_cnt, 1408, 64), f"Expected gate_up moment shape {(e_cnt, 1408, 64)}, got {gu_m_shape}"

    # 2. Verify `grad_accum = 4` byte-identical hold across microbatches 1..3 + synchronous step at microbatch 4!
    num_e, inter_dim, hid_dim = 6, 128, 256
    masters = {
        (e, p): Block16FP8MasterMatrix.from_float(
            torch.randn(inter_dim if p != "down_proj" else hid_dim, hid_dim if p != "down_proj" else inter_dim) * 0.08
        )
        for e in range(num_e)
        for p in ("gate_proj", "up_proj", "down_proj")
    }
    cb = ContiguousLayerExpertBank.from_master_dict(0, num_e, masters, pin_memory=(dev.type == "cuda"))
    pref = DoubleBufferedPCIePrefetcher([cb], dev)
    b_opt = Batched3DExpertApolloOptimizer(rank=16, lr=5e-3, weight_decay=0.0)
    moe_mod = SplitMemoryMoEExpertModule(0, num_e, {}, DDR5ExpertBankOptimizer(rank=16, lr=5e-3), nvfp4_qat=True).train()
    moe_mod.attach_turbo_engine(cb, pref, b_opt)

    backbone_proj = nn.Linear(hid_dim, hid_dim, bias=False).to(device=dev, dtype=torch.bfloat16)
    opt = ApolloMergedOptimizer(
        [{"params": [backbone_proj.weight], "kind": "apollo", "lr": 5e-3, "weight_decay": 0.0, "rank": 16}],
        seed=41026,
    )

    init_bb = backbone_proj.weight.detach().clone()
    init_gu_q = cb.gu_q_fp8.view(torch.uint8).detach().clone()
    init_gu_s = cb.gu_scale_f32.detach().clone()
    init_dn_q = cb.dn_q_fp8.view(torch.uint8).detach().clone()
    init_dn_s = cb.dn_scale_f32.detach().clone()

    grad_accum = 4
    opt.zero_grad(set_to_none=True)
    moe_mod.zero_pending_grads()
    for mb in range(1, grad_accum + 1):
        x = torch.randn(32, hid_dim, device=dev, dtype=torch.bfloat16) * 0.6
        h = backbone_proj(x)
        topk_idx = torch.randint(0, num_e, (32, 2), device=dev)
        topk_w = torch.softmax(torch.randn(32, 2, device=dev), dim=-1).to(torch.bfloat16)
        y = moe_mod.forward_routed(h, topk_idx, topk_w)
        loss = (y.float().square().mean() * 4.0) / grad_accum
        loss.backward()

        # Byte-level assertion: after microbatches 1, 2, 3 (AND after microbatch 4 backward prior to `opt.step()`),
        # ALL expert `q_fp8` and `scale_f32` bytes MUST remain 100% unchanged!
        assert torch.equal(cb.gu_q_fp8.view(torch.uint8), init_gu_q), f"gu_q_fp8 mutated prematurely at microbatch {mb}!"
        assert torch.equal(cb.gu_scale_f32, init_gu_s), f"gu_scale_f32 mutated prematurely at microbatch {mb}!"
        assert torch.equal(cb.dn_q_fp8.view(torch.uint8), init_dn_q), f"dn_q_fp8 mutated prematurely at microbatch {mb}!"
        assert torch.equal(cb.dn_scale_f32, init_dn_s), f"dn_scale_f32 mutated prematurely at microbatch {mb}!"
        assert len(b_opt.states) == 0, f"Batched3DExpertApolloOptimizer stepped prematurely at microbatch {mb}!"

    exp_sq = float(moe_mod.pending_grad_sq_norm_tensor().item())
    bb_sq = float(backbone_proj.weight.grad.detach().float().square().sum().item())
    expected_global_norm = math.sqrt(bb_sq + exp_sq)

    # 3a. Verify `max_grad_norm = 0.0` (`clip_coef == 0.0`) produces ZERO mutation on both backbone & experts!
    cb_zero = copy.deepcopy(cb)
    zero_opt = ApolloMergedOptimizer(
        [{"params": [backbone_proj.weight], "kind": "apollo", "lr": 5e-3, "weight_decay": 0.0, "rank": 16}],
        seed=41026,
    )
    diag_zero = zero_opt.step(max_grad_norm=0.0, extra_grad_sq_norm=exp_sq)
    assert diag_zero.clip_coef == 0.0
    assert torch.equal(backbone_proj.weight, init_bb)
    assert b_opt.update_3d_bank(
        layer_idx=99,
        proj_kind="down",
        q_fp8_cpu=cb_zero.dn_q_fp8,
        scale_f32_cpu=cb_zero.dn_scale_f32,
        q_fp8_gpu_cur=cb_zero.dn_q_fp8.to(dev),
        scale_f32_gpu_cur=cb_zero.dn_scale_f32.to(dev),
        grad_3d_gpu=moe_mod._pending_3d_grads["down"].to(dev),
        clip_coef=diag_zero.clip_coef,
    ) == 0
    assert torch.equal(cb_zero.dn_q_fp8.view(torch.uint8), init_dn_q)
    assert torch.equal(cb_zero.dn_scale_f32, init_dn_s)

    # 3b. Verify unified `clip_coef` after microbatch 4 steps BOTH backbone & experts synchronously!
    tight_max_norm = expected_global_norm * 0.25
    diag = opt.step(max_grad_norm=tight_max_norm, extra_grad_sq_norm=exp_sq)
    assert abs(diag.grad_norm - expected_global_norm) < 1e-4
    assert abs(diag.clip_coef - 0.25) < 1e-4

    updated_mats = moe_mod.apply_accumulated_expert_step(grad_scale=diag.clip_coef, compute_device=dev)
    assert updated_mats > 0
    assert not torch.equal(backbone_proj.weight, init_bb), "Backbone did not update after opt.step()!"
    assert not torch.equal(cb.dn_q_fp8.view(torch.uint8), init_dn_q) or not torch.equal(cb.dn_scale_f32, init_dn_s)

    # 3c. Verify `clip_coef` proportionality (`0.25` vs `1.0` is NOT canceled by `channel_scale`!)
    p_full = nn.Parameter(torch.randn(128, 64, device=dev, dtype=torch.float32) * 0.1)
    p_quart = nn.Parameter(p_full.detach().clone())
    w0 = p_full.detach().clone()
    g_fixed = torch.randn_like(p_full) * 2.0
    p_full.grad = g_fixed.clone()
    p_quart.grad = g_fixed.clone()

    opt_f = ApolloMergedOptimizer([{"params": [p_full], "kind": "apollo", "lr": 1e-2, "weight_decay": 0.0, "rank": 16}], seed=99)
    opt_q = ApolloMergedOptimizer([{"params": [p_quart], "kind": "apollo", "lr": 1e-2, "weight_decay": 0.0, "rank": 16}], seed=99)
    gn_1 = float(g_fixed.norm().item())
    opt_f.step(max_grad_norm=gn_1 * 10.0)        # clip_coef = 1.0
    opt_q.step(max_grad_norm=gn_1 * 0.25)        # clip_coef = 0.25
    delta_full = float((p_full - w0).norm().item())
    delta_quart = float((p_quart - w0).norm().item())
    step_ratio = delta_quart / max(delta_full, 1e-12)
    assert abs(step_ratio - 0.25) < 1e-4, f"APOLLO canceled clip_coef! Expected ratio 0.25, got {step_ratio}"
    print(
        f"[Gate0-2 PASS] device={dev} | down_moment={dn_m_shape} | gate_up_moment={gu_m_shape} | "
        f"global_norm={diag.grad_norm:.5f} | clip_coef={diag.clip_coef:.4f} | apollo_clip_ratio={step_ratio:.5f}"
    )


@dataclass
class _MockRepoTreeItem:
    path: str
    size: int
    lfs: dict[str, str] | None = None


class _MockPingPongHfApi:
    """In-memory mock of `huggingface_hub.HfApi` supporting fault injection (`fail_upload`, `corrupt_sha`)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.repos: dict[str, Path] = {}
        self.deleted_history: list[str] = []
        self.fail_next_upload = False
        self.corrupt_next_sha_repo: str | None = None

    def repo_dir(self, repo_id: str) -> Path:
        return self.root / repo_id.replace("/", "__")

    def create_repo(self, repo_id: str, repo_type: str = "model", private: bool = True, exist_ok: bool = True) -> None:
        d = self.repo_dir(repo_id)
        d.mkdir(parents=True, exist_ok=exist_ok)
        self.repos[repo_id] = d

    def delete_repo(self, repo_id: str, repo_type: str = "model", missing_ok: bool = True) -> None:
        self.deleted_history.append(repo_id)
        d = self.repo_dir(repo_id)
        if d.exists():
            shutil.rmtree(d)
        self.repos.pop(repo_id, None)

    def upload_folder(
        self,
        *,
        repo_id: str,
        repo_type: str,
        folder_path: str,
        path_in_repo: str,
        ignore_patterns: list[str] | None = None,
        commit_message: str = "",
    ) -> None:
        d = self.repo_dir(repo_id) / path_in_repo.strip("/")
        d.mkdir(parents=True, exist_ok=True)
        ignores = set(ignore_patterns or [])
        src = Path(folder_path)
        files = [fp for fp in sorted(src.rglob("*")) if fp.is_file() and str(fp.relative_to(src)) not in ignores]
        for idx, fp in enumerate(files):
            if self.fail_next_upload and idx == len(files) // 2:
                self.fail_next_upload = False
                raise ConnectionError("Simulated mid-upload Colab network disconnect!")
            rel = fp.relative_to(src)
            dst = d / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, dst)

    def upload_file(
        self,
        *,
        path_or_fileobj: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "model",
        commit_message: str = "",
    ) -> None:
        dst = self.repo_dir(repo_id) / path_in_repo.lstrip("/")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(path_or_fileobj), dst)

    def list_repo_tree(
        self,
        repo_id: str,
        *,
        path_in_repo: str = "",
        repo_type: str = "model",
        recursive: bool = True,
        expand: bool = True,
    ) -> list[_MockRepoTreeItem]:
        base = self.repo_dir(repo_id)
        if not base.exists():
            raise FileNotFoundError(repo_id)
        sub = base / path_in_repo.strip("/") if path_in_repo.strip("/") else base
        if not sub.exists():
            return []
        out: list[_MockRepoTreeItem] = []
        for fp in sorted(sub.rglob("*")):
            if fp.is_file():
                rel = str(fp.relative_to(base))
                digest = "0" * 64 if self.corrupt_next_sha_repo == repo_id and fp.suffix == ".safetensors" else sha256_file(fp)
                out.append(_MockRepoTreeItem(path=rel, size=fp.stat().st_size, lfs={"sha256": digest}))
        return out

    def download_file(self, *, repo_id: str, filename: str, repo_type: str = "model") -> str:
        fp = self.repo_dir(repo_id) / filename
        if not fp.is_file():
            raise FileNotFoundError(f"{repo_id}:{filename}")
        return str(fp)


def test_gate0_pingpong_dual_repo_backup_zero_single_point_loss() -> None:
    """Mid-upload network drop or remote SHA-256 corruption on `standby_repo` MUST NEVER delete `live_repo`."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mock_api = _MockPingPongHfApi(root / "hf_cloud")
        mgr = PingPongHFCheckpointManager(
            hf_user="TassP0lar",
            api=mock_api,
            download_fn=mock_api.download_file,
        )

        slot = root / "local_slot"
        slot.mkdir()
        (slot / "active_backbone.safetensors").write_bytes(b"backbone_step_100_" * 64)
        (slot / "routed_experts_master.safetensors").write_bytes(b"experts_step_100_" * 128)

        # 1. Step 100 initial upload -> lands on `ckpt-a`
        r1 = mgr.upload_and_rotate(
            slot, subfolder="colab_v4_clean_s1", step=100, stage="sft", sampler_state={"step": 100}, upload_full=True
        )
        assert r1["active_repo"] == mgr.repo_a
        assert r1["pruned_previous_live"] is False

        # 2. Step 200 mid-upload disconnect while uploading to `ckpt-b` -> `ckpt-a` (step 100) MUST remain 100% intact!
        (slot / "active_backbone.safetensors").write_bytes(b"backbone_step_200_" * 64)
        (slot / "routed_experts_master.safetensors").write_bytes(b"experts_step_200_" * 128)
        mock_api.fail_next_upload = True
        with pytest.raises(ConnectionError):
            mgr.upload_and_rotate(
                slot, subfolder="colab_v4_clean_s1", step=200, stage="sft", sampler_state={"step": 200}, upload_full=True
            )
        live_after_crash = mgr.find_latest_valid_remote("colab_v4_clean_s1")
        assert live_after_crash is not None
        assert live_after_crash["repo_id"] == mgr.repo_a
        assert live_after_crash["step"] == 100

        # 3. Step 200 remote SHA-256 corruption on `ckpt-b` -> `verify_remote_slot` rejects & preserves `ckpt-a`!
        mock_api.corrupt_next_sha_repo = mgr.repo_b
        with pytest.raises(RuntimeError, match="SHA256 mismatch"):
            mgr.upload_and_rotate(
                slot, subfolder="colab_v4_clean_s1", step=200, stage="sft", sampler_state={"step": 200}, upload_full=True
            )
        mock_api.corrupt_next_sha_repo = None
        live_after_sha_err = mgr.find_latest_valid_remote("colab_v4_clean_s1")
        assert live_after_sha_err is not None
        assert live_after_sha_err["repo_id"] == mgr.repo_a
        assert live_after_sha_err["step"] == 100

        # 4. Step 200 clean retry -> `ckpt-b` verified active AND old `ckpt-a` pruned!
        r2 = mgr.upload_and_rotate(
            slot, subfolder="colab_v4_clean_s1", step=200, stage="sft", sampler_state={"step": 200}, upload_full=True
        )
        assert r2["active_repo"] == mgr.repo_b
        assert r2["previous_live_repo"] == mgr.repo_a
        assert r2["pruned_previous_live"] is True
        assert not mock_api.repo_dir(mgr.repo_a).exists()

        # 5. Step 300 clean rotation back -> `ckpt-a` verified active AND old `ckpt-b` pruned!
        (slot / "active_backbone.safetensors").write_bytes(b"backbone_step_300_" * 64)
        r3 = mgr.upload_and_rotate(
            slot, subfolder="colab_v4_clean_s1", step=300, stage="sft", sampler_state={"step": 300}, upload_full=True
        )
        assert r3["active_repo"] == mgr.repo_a
        assert r3["previous_live_repo"] == mgr.repo_b
        assert r3["pruned_previous_live"] is True
        assert not mock_api.repo_dir(mgr.repo_b).exists()
        latest = mgr.find_latest_valid_remote("colab_v4_clean_s1")
        assert latest is not None and latest["step"] == 300 and latest["repo_id"] == mgr.repo_a
        print(
            f"[Gate0-3 PASS] step100={r1['active_repo']} -> crash_survived={live_after_crash['step']} -> "
            f"sha_err_survived={live_after_sha_err['step']} -> step200={r2['active_repo']} -> step300={r3['active_repo']}"
        )
