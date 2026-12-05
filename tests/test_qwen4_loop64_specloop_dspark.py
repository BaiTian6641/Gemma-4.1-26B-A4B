"""Unit tests for Qwen4-35B-A3B-Loop64 + SpecLoop-MP (Math/Physics Sub-Loop) + DSpark Drafter (`Q27.2`)."""
from __future__ import annotations

import torch
import torch.nn as nn

from gemma41.qwen4_engine import (
    Qwen4DSparkDrafter,
    Qwen4Loop64Config,
    Qwen4MiddleLoop64Controller,
    Qwen4PassRouterAdapter,
    Qwen4SinkhornMHCMixer,
    sinkhorn_knopp_birkhoff,
)


class _Dummy4StreamLayer(nn.Module):
    def __init__(self, stream_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Linear(stream_dim, stream_dim, bias=False)
        nn.init.normal_(self.proj.weight, std=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * torch.tanh(self.proj(x))


def test_sinkhorn_birkhoff_doubly_stochastic_and_non_expansive() -> None:
    torch.manual_seed(41026)
    logits = torch.randn(4, 4) * 2.0
    p = sinkhorn_knopp_birkhoff(logits, iters=32)
    assert torch.allclose(p.sum(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(p.sum(dim=-2), torch.ones(4), atol=1e-4)
    # Spectral norm of any doubly-stochastic matrix is <= 1
    smax = float(torch.linalg.svdvals(p).max().item())
    assert smax <= 1.0005

    mhc = Qwen4SinkhornMHCMixer(hidden_size=32, hc_count=4)
    h_entry = torch.randn(2, 6, 128)
    h_prev = h_entry + torch.randn(2, 6, 128) * 5.0
    h_in = mhc.prepare_reentry(h_entry, h_prev)
    rms_e = h_entry.view(2, 6, 4, 32).pow(2).mean(-1).sqrt()
    rms_in = h_in.view(2, 6, 4, 32).pow(2).mean(-1).sqrt()
    assert bool((rms_in <= rms_e + 1e-4).all())


def test_qwen4_loop64_step0_exact_identity_and_nonzero_grad() -> None:
    cfg = Qwen4Loop64Config(
        num_physical_layers=40,
        loop_start=12,
        loop_end=35,
        loop_passes=2,
        hidden_size=32,
        hc_count=4,
        num_experts=16,
        router_adapter_rank=8,
        spec_rank=16,
        asymmetric_loop_enabled=False,
        math_physics_subloop=(20, 27),
        mp_formulation_subloop=None,
    )
    assert cfg.effective_main_layers == 64
    layers = nn.ModuleList([_Dummy4StreamLayer(128) for _ in range(40)])
    ctrl = Qwen4MiddleLoop64Controller(cfg)

    x = torch.randn(2, 5, 128)
    # Reference native 40L forward
    h_ref = x
    for lyr in layers:
        h_ref = lyr(h_ref)

    def _call(li: int, mod: nn.Module, h: torch.Tensor, pass_idx: int) -> torch.Tensor:
        return mod(h)

    h_loop, tel = ctrl.forward_layers(layers, x, _call, use_mord_spec=False, enable_mp_subloop=True)
    max_diff = float((h_loop - h_ref).abs().max().item())
    assert max_diff == 0.0, f"Step-0 must be bit-exact 0.0 identity, got {max_diff}"
    assert tel["effective_main_layers"] == 64

    # Verify non-zero step-1 gradient on both Pass-2 gate and Math/Physics sub-loop gate!
    loss = h_loop.pow(2).mean()
    loss.backward()
    assert ctrl.bridge_pass2.alpha_gate.grad is not None
    assert float(ctrl.bridge_pass2.alpha_gate.grad.abs().max().item()) > 0.0
    assert ctrl.bridge_mp is not None and ctrl.bridge_mp.alpha_gate.grad is not None
    assert float(ctrl.bridge_mp.alpha_gate.grad.abs().max().item()) > 0.0


def test_math_physics_subloop_zero_tax_on_casual_dialogue_tokens() -> None:
    cfg = Qwen4Loop64Config(
        num_physical_layers=40,
        loop_start=12,
        loop_end=35,
        loop_passes=2,
        hidden_size=32,
        hc_count=4,
        num_experts=16,
        router_adapter_rank=8,
        spec_rank=16,
        asymmetric_loop_enabled=False,
        math_physics_subloop=(20, 27),
        mp_formulation_subloop=None,
    )
    layers = nn.ModuleList([_Dummy4StreamLayer(128) for _ in range(40)])
    ctrl = Qwen4MiddleLoop64Controller(cfg).eval()
    # Non-zero MP gate to verify conditional masking genuinely distinguishes casual vs math tokens
    with torch.no_grad():
        ctrl.bridge_mp.alpha_gate.fill_(0.5)

    pass3_calls = []

    def _call(li: int, mod: nn.Module, h: torch.Tensor, pass_idx: int) -> torch.Tensor:
        if pass_idx == 3:
            pass3_calls.append(li)
        return mod(h)

    x = torch.randn(1, 6, 128)
    # 1. Casual dialogue: 0% MP tokens -> ZERO pass-3 layer executions!
    casual_mask = torch.zeros(1, 6, dtype=torch.bool)
    _, tel_c = ctrl.forward_layers(layers, x, _call, enable_mp_subloop=True, force_mp_mask=casual_mask)
    assert tel_c["mp_trigger_ratio"] == 0.0
    assert len(pass3_calls) == 0

    # 2. Math/Physics derivation: 2/6 tokens trigger pass-3 strictly on L20..L27 (8 layers)
    mp_mask = torch.tensor([[False, False, True, True, False, False]])
    _, tel_m = ctrl.forward_layers(layers, x, _call, enable_mp_subloop=True, force_mp_mask=mp_mask)
    assert abs(tel_m["mp_trigger_ratio"] - (2.0 / 6.0)) < 1e-5
    assert pass3_calls == list(range(20, 28))


def test_pass_router_adapter_and_dspark_drafter() -> None:
    rad = Qwen4PassRouterAdapter(hidden_size=64, num_experts=256, rank=16)
    x = torch.randn(3, 64)
    # Zero-init up_proj -> exact zero residual at step 0
    assert float(rad(x).abs().max().item()) == 0.0

    drafter = Qwen4DSparkDrafter(
        target_hidden=64,
        num_taps=5,
        d_draft=64,
        n_layers=2,
        n_heads=4,
        markov_rank=32,
        max_block_size=12,
        hot_vocab_size=256,
    )
    taps = torch.randn(2, 5 * 64)
    anc = torch.randn(2, 64)
    u = drafter.draft_parallel_features(taps, anc, block_size=10)
    assert u.shape == (2, 9, 64)
    hot_w = torch.randn(256, 64)
    logits, surv = drafter.dspark_markov_step(u[:, 0, :], anc, hot_w)
    assert logits.shape == (2, 256)
    assert surv.shape == (2,)
    b_eff = drafter.dynamic_truncate_block_len(torch.tensor([0.9, 0.8, 0.7, 0.2, 0.1]), threshold=0.45)
    assert b_eff == 3


def test_chunked_voice_v3_loss_matches_full_vocab_exact() -> None:
    import torch.nn as nn
    import torch.nn.functional as F
    from gemma41.qwen4_engine.qwen4_voice_v3 import (
        compute_qwen4_voice_v3_chunked_loss,
        compute_qwen4_voice_v3_composite_loss,
    )

    torch.manual_seed(7)
    vocab, hidden, seq_c, seq_r = 128, 32, 24, 20
    lm_head = nn.Linear(hidden, vocab, bias=False)
    ch_h1 = torch.randn(1, seq_c, hidden, requires_grad=True)
    rj_h1 = torch.randn(1, seq_r, hidden, requires_grad=True)
    ch_h2 = ch_h1.detach().clone().requires_grad_(True)
    rj_h2 = rj_h1.detach().clone().requires_grad_(True)

    # Embed a repeated 4-gram inside <think>(100).. </think>(101) to trigger SLAP too
    ch_ids = torch.tensor([[1, 2, 3, 100, 11, 12, 13, 14, 15, 16, 17, 18, 11, 12, 13, 14, 15, 16, 17, 18, 101, 20, 21, 22]])
    ch_lbl = ch_ids.clone()
    ch_lbl[:, :3] = -100
    rj_ids = torch.randint(0, vocab, (1, seq_r))
    rj_lbl = rj_ids.clone()
    rj_lbl[:, :3] = -100
    slop_pos = [(0, 2, 77)]

    def _chunked_ce(h: torch.Tensor, y: torch.Tensor, *, chunk_tokens: int = 8) -> torch.Tensor:
        sh = h[:, :-1, :].reshape(-1, h.shape[-1])
        sy = y[:, 1:].reshape(-1)
        valid = (sy != -100).sum().clamp_min(1).float()
        acc = h.new_zeros((), dtype=torch.float32)
        for s in range(0, sh.shape[0], chunk_tokens):
            yc = sy[s : s + chunk_tokens]
            if not bool((yc != -100).any()):
                continue
            acc = acc + F.cross_entropy(lm_head(sh[s : s + chunk_tokens]).float(), yc, ignore_index=-100, reduction="sum")
        return acc / valid

    full_loss, m_full = compute_qwen4_voice_v3_composite_loss(
        chosen_logits=lm_head(ch_h1),
        chosen_ids=ch_ids,
        chosen_labels=ch_lbl,
        rejected_logits=lm_head(rj_h1),
        rejected_labels=rj_lbl,
        slop_branch_positions=slop_pos,
        think_start_id=100,
        think_end_id=101,
    )
    chunk_loss, m_chunk = compute_qwen4_voice_v3_chunked_loss(
        lm_head=lm_head,
        chunked_ce_fn=_chunked_ce,
        chosen_hidden=ch_h2,
        chosen_ids=ch_ids,
        chosen_labels=ch_lbl,
        rejected_hidden=rj_h2,
        rejected_labels=rj_lbl,
        slop_branch_positions=slop_pos,
        think_start_id=100,
        think_end_id=101,
        chunk_tokens=7,
    )
    assert abs(float(full_loss.item()) - float(chunk_loss.item())) < 1e-5, (m_full, m_chunk)
    assert m_full["slap_loop_hits"] == m_chunk["slap_loop_hits"] >= 1.0
    full_loss.backward()
    chunk_loss.backward()
    assert torch.allclose(ch_h1.grad, ch_h2.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(rj_h1.grad, rj_h2.grad, atol=1e-5, rtol=1e-4)


def test_export_modelopt_mixed_preserves_tiktoken_shapes_and_frozen_shards(tmp_path) -> None:
    import json
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch.nn as nn
    from gemma41.qwen4_engine.qwen4_loader import LoadedQwen4SurgicalBundle, Qwen4SurgicalFreezeConfig
    from gemma41.qwen4_engine.qwen4_quant import Qwen4MXFP8Linear, pack_mxfp8_weight

    src = tmp_path / "src_model"
    src.mkdir()
    (src / "tiktoken.model").write_bytes(b"FAKE_TIKTOKEN_VOCAB")
    (src / "tokenizer-compat").mkdir()
    (src / "tokenizer-compat" / "compat.json").write_text('{"ok": true}', encoding="utf-8")
    (src / "config.json").write_text('{"model_type": "qwen4"}', encoding="utf-8")

    # Shard 1: completely frozen tensor
    s1 = {"model.language_model.embed_tokens.weight": torch.randn(16, 32, dtype=torch.bfloat16)}
    save_file(s1, str(src / "model-00001-of-00002.safetensors"))

    # Shard 2: trainable MXFP8 + BF16 router
    w_init = torch.randn(32, 64, dtype=torch.bfloat16)
    q8, sc8 = pack_mxfp8_weight(w_init)
    gate_w = torch.randn(8, 32, dtype=torch.bfloat16)
    s2 = {
        "model.language_model.layers.12.self_attn.q_proj.weight": q8,
        "model.language_model.layers.12.self_attn.q_proj.weight_scale": sc8,
        "model.language_model.layers.12.mlp.gate.weight": gate_w,
    }
    save_file(s2, str(src / "model-00002-of-00002.safetensors"))
    wm = {
        **{k: "model-00001-of-00002.safetensors" for k in s1},
        **{k: "model-00002-of-00002.safetensors" for k in s2},
    }
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

    # Build minimal dummy LM with matching wrapped router & MXFP8 linear
    class _DummyGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_gate = nn.Linear(32, 8, bias=False, dtype=torch.bfloat16)

    class _DummyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleDict({"12": nn.ModuleDict({"mlp": nn.ModuleDict({"gate": _DummyGate()})})})

    lm = _DummyLM()
    mx = Qwen4MXFP8Linear(w_init + 0.1, ste_enabled=True)
    bundle = LoadedQwen4SurgicalBundle(
        model_dir=src,
        config=None,
        tokenizer=None,
        lm=lm,
        lm_head=nn.Linear(32, 16, bias=False),
        moe_banks=[],
        mxfp8_modules={"model.language_model.layers.12.self_attn.q_proj": mx},
        weight_map=wm,
        shard_handles={},
        device=torch.device("cpu"),
        secondary_device=None,
        freeze_cfg=Qwen4SurgicalFreezeConfig(),
    )

    out = tmp_path / "exported"
    res = bundle.export_modelopt_mixed_vllm_checkpoint(out)
    assert res["shards"] == 2
    assert res["overridden_tensors"] == 3
    assert res["passthrough_frozen_tensors"] == 1
    assert (out / "tiktoken.model").read_bytes() == b"FAKE_TIKTOKEN_VOCAB"
    assert (out / "tokenizer-compat" / "compat.json").exists()
    assert (out / "model.safetensors.index.json").exists()
    assert (out / "model-00001-of-00002.safetensors").read_bytes() == (src / "model-00001-of-00002.safetensors").read_bytes()
    with safe_open(str(out / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as sf:
        assert sf.get_tensor("model.language_model.layers.12.self_attn.q_proj.weight").dtype == torch.float8_e4m3fn
        assert sf.get_tensor("model.language_model.layers.12.self_attn.q_proj.weight_scale").dtype == torch.uint8
        assert sf.get_tensor("model.language_model.layers.12.mlp.gate.weight").dtype == torch.bfloat16
