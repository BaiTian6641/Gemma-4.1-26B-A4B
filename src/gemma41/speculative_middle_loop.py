"""Layer 1 (`SpecLoop` - Depth/Multi-Pass Axis) Acceleration for Gemma 4.1 (`v6.1`).

Implements the depth-axis speculative loop primitives orthogonal to token-axis `DFlash-DSpark`:
1. `DualLoopCacheManager`: Sliding-window eviction snapshots, exact boundary rollback crop,
   and global-layer `L{loop_end}` sync invariant assertions across `main_cache` & `pass2_cache`.
2. `OverprovisionedSlidingRingBuffer` (IEEE Theorem 2): Physical ring capacity
   `S_alloc = sliding_window + max_spec_block + 1` (e.g. `1024 + 16 + 1 = 1041`) giving
   `O(1)` zero-copy rollback that stays pairwise-disjoint from active sliding history.
3. `Pass1ToPass2KVForwarder` (`Solution B-KV1` + IEEE Theorem 3): `SO(D)` RoPE-commutative
   block-2x2 conformal-orthogonal KV forwarder (`Gamma_K(RoPE_t(k)) == RoPE_t(Gamma_K(k))`),
   supporting both per-2D-frequency-plane (`conformal_2x2`) and `per_head_scalar` modes,
   plus zero-hole `prefill_scatter_pass2_kv` for `MoRD` prefill.
4. `LatentDeltaSpeculator` (`g_phi` / `hat_F_phi`): Dual FP32 RMSNorm + optional multi-pass
   step embedding `e_step(k)` + GeGLU low-rank bottleneck + zero-init `out_proj` + detached
   scalar curvature/rejection risk head `s_t`.
5. `SinkhornMHCPicardMixer` (IEEE Proposition 1 + `Loop60 M2/M3/M4`): Log-space Sinkhorn-Knopp
   Birkhoff doubly-stochastic projection (`||M||_2 <= 1`), non-expansive RMS ball clamping,
   `[0, 1]` convex residual gating, and pass-axis batched parallel Picard fixed-point verifier.
6. `verify_18_layers_from_cached_stem` & `SelfSpeculativeLoopDecoder` (Route A): Zero-recompute
   18-layer suffix verification (`-57.1%` layers) with lossless greedy & stochastic rejection.
7. `AdaptiveMiddleLoopSkipper` (Route B `MoRD`): Token-selective Pass-2 bypass with compacted
   active-token scatter execution and zero KV holes for Prefill & Verify.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from .common import atomic_write_json
from .middle_layer_loop import TweakedGemma4MiddleLoopController, _sync_or_create_pass2_cache
from .split_moe_trainer import StreamingSafetensorsWriter


# ---------------------------------------------------------------------------
# 1. DualLoopCacheManager (Exact Sliding-Window Boundary Rollback & Sync)
# ---------------------------------------------------------------------------


class SlidingEvictionSlice(tuple):
    """2-tuple `(head_k, head_v)` carrying `(base_len, pre_phys_len)` metadata for exact rollback."""

    base_len: int
    pre_phys_len: int

    def __new__(
        cls,
        head_k: torch.Tensor,
        head_v: torch.Tensor,
        *,
        base_len: int,
        pre_phys_len: int,
    ) -> SlidingEvictionSlice:
        obj = super().__new__(cls, (head_k, head_v))
        obj.base_len = int(base_len)
        obj.pre_phys_len = int(pre_phys_len)
        return obj


def _is_sliding_cache_layer(lyr: Any, cur_total_len: int, sw: int) -> bool:
    if getattr(lyr, "is_sliding", False):
        return True
    if getattr(lyr, "sliding_window", None) is not None:
        return True
    max_len = getattr(lyr, "max_cache_len", None)
    if max_len is not None and int(max_len) <= int(sw):
        return True
    keys = getattr(lyr, "keys", None)
    if isinstance(keys, torch.Tensor) and cur_total_len > int(keys.shape[-2]):
        return True
    return False


class DualLoopCacheManager:
    """Maintains strict length & sliding-window invariants across `main_cache` and `_gemma41_pass2_cache`."""

    @staticmethod
    def snapshot_sliding_eviction(
        cache: Any,
        layer_indices: Iterable[int],
        cur_total_len: int,
        max_append: int,
        sw: int = 1024,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Backup leftmost sliding-window KV entries that could be evicted by appending up to `max_append` tokens."""
        snap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        cur_total_len = int(cur_total_len)
        max_append = int(max_append)
        sw = int(sw)
        if max_append <= 0 or cur_total_len <= 0 or cur_total_len + max_append < max(1, sw - 1):
            return snap
        if not hasattr(cache, "layers"):
            return snap

        n_layers = len(cache.layers)
        for li in layer_indices:
            if li < 0 or li >= n_layers:
                continue
            lyr = cache.layers[li]
            keys = getattr(lyr, "keys", None)
            values = getattr(lyr, "values", None)
            if keys is None or values is None:
                continue
            if not _is_sliding_cache_layer(lyr, cur_total_len, sw):
                continue
            pre_phys_len = int(keys.shape[-2])
            evict_n = min(max_append, pre_phys_len)
            if evict_n > 0:
                snap[li] = SlidingEvictionSlice(
                    keys[..., :evict_n, :].clone(),
                    values[..., :evict_n, :].clone(),
                    base_len=cur_total_len,
                    pre_phys_len=pre_phys_len,
                )
        return snap

    @staticmethod
    def crop_layer_range(
        cache: Any,
        layer_indices: Iterable[int],
        target_seq_len: int,
        cur_seq_len: int,
        sliding_snap: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        """Crop a subset of cache layers from `cur_seq_len` back to `target_seq_len`, restoring evicted sliding KVs."""
        target_seq_len = int(target_seq_len)
        cur_seq_len = int(cur_seq_len)
        drop_n = cur_seq_len - target_seq_len
        if drop_n <= 0 or not hasattr(cache, "layers"):
            return

        prefetch_stream = getattr(cache, "prefetch_stream", None)
        if prefetch_stream is not None and torch.cuda.is_available():
            torch.cuda.current_stream().wait_stream(prefetch_stream)

        n_layers = len(cache.layers)
        for li in layer_indices:
            if li < 0 or li >= n_layers:
                continue
            lyr = cache.layers[li]
            keys = getattr(lyr, "keys", None)
            values = getattr(lyr, "values", None)
            if keys is None or values is None:
                continue

            l_post = int(keys.shape[-2])
            keep_right = max(0, l_post - drop_n)
            kept_k = keys[..., :keep_right, :]
            kept_v = values[..., :keep_right, :]

            if sliding_snap and li in sliding_snap:
                entry = sliding_snap[li]
                head_k, head_v = entry[0], entry[1]
                if isinstance(entry, SlidingEvictionSlice):
                    m_appended = cur_seq_len - entry.base_len
                    evicted = max(0, m_appended + entry.pre_phys_len - l_post)
                    evicted = min(evicted, int(head_k.shape[-2]))
                    need_restore = min(evicted, drop_n)
                    if need_restore > 0:
                        start_idx = evicted - need_restore
                        restore_k = head_k[..., start_idx:evicted, :].to(device=kept_k.device, dtype=kept_k.dtype)
                        restore_v = head_v[..., start_idx:evicted, :].to(device=kept_v.device, dtype=kept_v.dtype)
                        lyr.keys = torch.cat([restore_k, kept_k], dim=-2)
                        lyr.values = torch.cat([restore_v, kept_v], dim=-2)
                    else:
                        lyr.keys = kept_k
                        lyr.values = kept_v
                else:
                    need_restore = min(drop_n, int(head_k.shape[-2]))
                    if need_restore > 0:
                        restore_k = head_k[..., -need_restore:, :].to(device=kept_k.device, dtype=kept_k.dtype)
                        restore_v = head_v[..., -need_restore:, :].to(device=kept_v.device, dtype=kept_v.dtype)
                        lyr.keys = torch.cat([restore_k, kept_k], dim=-2)
                        lyr.values = torch.cat([restore_v, kept_v], dim=-2)
                    else:
                        lyr.keys = kept_k
                        lyr.values = kept_v
            else:
                lyr.keys = kept_k
                lyr.values = kept_v

            if hasattr(lyr, "cumulative_length"):
                lyr.cumulative_length = int(target_seq_len)
            if hasattr(lyr, "_seen_tokens"):
                lyr._seen_tokens = int(target_seq_len)

    @staticmethod
    def assert_sync_invariant(
        main_cache: Any,
        loop_start: int = 12,
        loop_end: int = 23,
    ) -> int:
        """Verify all `main_cache` layers and `pass2_cache[loop_start..loop_end]` agree with global `L{loop_end}`."""
        p2 = getattr(main_cache, "_gemma41_pass2_cache", None)
        if p2 is None:
            raise AssertionError("Missing `_gemma41_pass2_cache` on main_cache.")
        ref_len = int(p2.get_seq_length(loop_end))
        if hasattr(main_cache, "layers"):
            for i in range(len(main_cache.layers)):
                main_len = int(main_cache.get_seq_length(i))
                if main_len != ref_len:
                    raise AssertionError(
                        f"main_cache L{i} length {main_len} desynced vs pass2_cache L{loop_end} length {ref_len}"
                    )
        for i in range(loop_start, loop_end + 1):
            p2_len = int(p2.get_seq_length(i))
            if p2_len != ref_len:
                raise AssertionError(
                    f"pass2_cache L{i} length {p2_len} desynced vs pass2_cache L{loop_end} length {ref_len}"
                )
        return ref_len


# ---------------------------------------------------------------------------
# 2. OverprovisionedSlidingRingBuffer (IEEE Theorem 2: S_alloc = S + B_max + 1)
# ---------------------------------------------------------------------------


class OverprovisionedSlidingRingBuffer:
    """Zero-copy `O(1)` rollback sliding-window KV ring buffer (IEEE Theorem 2).

    Allocates `S_alloc = sliding_window + max_spec_block + 1` physical slots (default `1041`
    for `S = 1024, B_max = 16`). Because speculative writes at `[n_T .. n_T + B]` and active
    committed history `[max(0, n_T + tau - S) .. n_T - 1]` satisfy:
        `1 <= p_spec - p_hist <= S + B_max < S_alloc`,
    they are strictly pairwise disjoint modulo `S_alloc`. Rollback resets the logical write
    pointer in `O(1)` time with `0` tensor copies and bit-exact equivalence to serial execution.
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        sliding_window: int = 1024,
        max_spec_block: int = 16,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        if sliding_window < 1 or max_spec_block < 1:
            raise ValueError("sliding_window and max_spec_block must be >= 1")
        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.sliding_window = int(sliding_window)
        self.max_spec_block = int(max_spec_block)
        self.s_alloc = self.sliding_window + self.max_spec_block + 1

        dev = torch.device(device)
        self.k_buf = torch.zeros(
            (self.batch_size, self.num_kv_heads, self.s_alloc, self.head_dim),
            dtype=dtype,
            device=dev,
        )
        self.v_buf = torch.zeros(
            (self.batch_size, self.num_kv_heads, self.s_alloc, self.head_dim),
            dtype=dtype,
            device=dev,
        )
        self.pos_buf = torch.full((self.s_alloc,), -1, dtype=torch.long, device=dev)
        self.committed_len: int = 0
        self.write_cursor: int = 0
        self.rollback_count: int = 0
        self.rollback_copy_bytes: int = 0

    def write_speculative(self, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> None:
        """Write a speculative block `[B, H_kv, m, D]` starting at logical position `start_pos`."""
        start_pos = int(start_pos)
        if start_pos < 0:
            raise ValueError(f"start_pos must be >= 0, got {start_pos}")
        m = int(k.shape[-2])
        if m == 0:
            return
        if m > self.max_spec_block + 1:
            raise ValueError(
                f"Speculative write length {m} exceeds max_spec_block + 1 ({self.max_spec_block + 1})"
            )
        dev = self.k_buf.device
        positions = torch.arange(start_pos, start_pos + m, dtype=torch.long, device=dev)
        slots = positions % self.s_alloc
        self.k_buf[:, :, slots, :] = k.to(device=dev, dtype=self.k_buf.dtype)
        self.v_buf[:, :, slots, :] = v.to(device=dev, dtype=self.v_buf.dtype)
        self.pos_buf[slots] = positions
        self.write_cursor = start_pos + m

    def write_committed(self, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> None:
        """Write an arbitrary-length committed prefill/append sequence into the ring buffer."""
        start_pos = int(start_pos)
        m = int(k.shape[-2])
        if m == 0:
            return
        dev = self.k_buf.device
        # Only the final `min(m, s_alloc)` tokens survive wraparound; write them cleanly in order.
        if m > self.s_alloc:
            offset = m - self.s_alloc
            k = k[..., offset:, :]
            v = v[..., offset:, :]
            start_pos += offset
            m = self.s_alloc
        positions = torch.arange(start_pos, start_pos + m, dtype=torch.long, device=dev)
        slots = positions % self.s_alloc
        self.k_buf[:, :, slots, :] = k.to(device=dev, dtype=self.k_buf.dtype)
        self.v_buf[:, :, slots, :] = v.to(device=dev, dtype=self.v_buf.dtype)
        self.pos_buf[slots] = positions
        self.write_cursor = start_pos + m
        self.committed_len = self.write_cursor

    def commit(self, new_committed_len: int) -> None:
        new_committed_len = int(new_committed_len)
        if new_committed_len < 0 or new_committed_len > self.write_cursor:
            raise ValueError(f"Invalid commit length {new_committed_len} (write_cursor={self.write_cursor})")
        self.committed_len = new_committed_len
        self.write_cursor = new_committed_len

    def rollback_o1(self, new_committed_len: int) -> None:
        """`O(1)` zero-copy rollback resetting logical cursors without touching KV tensor memory."""
        new_committed_len = int(new_committed_len)
        if new_committed_len < 0 or new_committed_len > self.write_cursor:
            raise ValueError(f"Invalid rollback length {new_committed_len} (write_cursor={self.write_cursor})")
        self.committed_len = new_committed_len
        self.write_cursor = new_committed_len
        self.rollback_count += 1

    def read_active_window(
        self,
        query_pos: int,
        *,
        committed_only: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return chronologically ordered `(k_win, v_win, logical_positions)` for `0 <= query_pos - p_k < S`."""
        query_pos = int(query_pos)
        limit = self.committed_len if committed_only else self.write_cursor
        max_pos = min(query_pos, limit - 1)
        win_start = max(0, query_pos - self.sliding_window + 1)
        dev = self.k_buf.device
        if max_pos < win_start:
            empty_k = self.k_buf[:, :, :0, :]
            empty_v = self.v_buf[:, :, :0, :]
            empty_p = torch.empty((0,), dtype=torch.long, device=dev)
            return empty_k, empty_v, empty_p
        positions = torch.arange(win_start, max_pos + 1, dtype=torch.long, device=dev)
        slots = positions % self.s_alloc
        return self.k_buf[:, :, slots, :], self.v_buf[:, :, slots, :], positions

    def read_ring_with_mask(
        self,
        query_pos: int,
        *,
        committed_only: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return raw ring buffers plus boolean physical-slot mask `0 <= query_pos - p_k < S` (zero gather)."""
        query_pos = int(query_pos)
        limit = self.committed_len if committed_only else self.write_cursor
        max_pos = min(query_pos, limit - 1)
        win_start = max(0, query_pos - self.sliding_window + 1)
        valid_mask = (self.pos_buf >= win_start) & (self.pos_buf <= max_pos)
        return self.k_buf, self.v_buf, valid_mask


# ---------------------------------------------------------------------------
# 3. Pass1ToPass2KVForwarder (Solution B-KV1 + Theorem 3 SO(D) Conformal 2x2)
# ---------------------------------------------------------------------------


def apply_rope_2d(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rope_layout: str = "rotate_half",
) -> torch.Tensor:
    """Apply 2D rotary position embedding using either HF `rotate_half` or `interleaved` pairing."""
    if rope_layout == "rotate_half":
        x1, x2 = x.chunk(2, dim=-1)
        rot_half = torch.cat((-x2, x1), dim=-1)
        return x * cos + rot_half * sin
    if rope_layout == "interleaved":
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        c_half = cos[..., 0::2] if cos.shape[-1] == x.shape[-1] else cos
        s_half = sin[..., 0::2] if sin.shape[-1] == x.shape[-1] else sin
        y_even = x_even * c_half - x_odd * s_half
        y_odd = x_even * s_half + x_odd * c_half
        return torch.stack((y_even, y_odd), dim=-1).flatten(-2)
    raise ValueError(f"Unsupported rope_layout: {rope_layout!r}")


class Pass1ToPass2KVForwarder(nn.Module):
    """RoPE-commutative `SO(D)` conformal-orthogonal Pass-1 -> Pass-2 KV forwarder (`Solution B-KV1` & Theorem 3).

    Supports:
    - `mode="conformal_2x2"` (default, IEEE Theorem 3): per-head per-2D-frequency-plane block-2x2
      conformal-orthogonal transform `Gamma_K = diag(a, -b; b, a)` + diagonal `diag(v_scale)`.
      Strictly satisfies `Gamma_K(RoPE_t(k)) == RoPE_t(Gamma_K(k))` for all positions `t` and
      all rotary/NoPE `p-RoPE` subspaces!
    - `mode="per_head_scalar"`: compact per-head `(k_scale, k_ortho, v_scale)` scalars.
    Initialized at `a = 1, b = 0, v = 1` (exact identity at Step 0).
    """

    def __init__(
        self,
        text_config: Any,
        loop_start: int = 12,
        loop_end: int = 23,
        *,
        mode: str = "conformal_2x2",
        rope_layout: str = "rotate_half",
    ) -> None:
        super().__init__()
        if mode not in ("conformal_2x2", "per_head_scalar"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'conformal_2x2' or 'per_head_scalar'")
        if rope_layout not in ("rotate_half", "interleaved"):
            raise ValueError(f"Unsupported rope_layout {rope_layout!r}")

        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.mode = str(mode)
        self.rope_layout = str(rope_layout)

        self.k_scale = nn.ParameterDict()
        self.k_ortho = nn.ParameterDict()
        self.v_scale = nn.ParameterDict()

        layer_types = getattr(text_config, "layer_types", None)
        per_layer_cfg = getattr(text_config, "per_layer_config", None)
        cfg_dict = getattr(text_config, "__dict__", {})

        def _safe_cfg_int(attr: str, default: int) -> int:
            if attr in cfg_dict and cfg_dict[attr] is not None:
                return int(cfg_dict[attr])
            try:
                val = getattr(text_config, attr, None)
            except Exception:
                val = None
            return int(val) if val is not None else int(default)

        base_h_kv = _safe_cfg_int("num_key_value_heads", 8)
        glob_h_kv = _safe_cfg_int("num_global_key_value_heads", base_h_kv)
        fallback_d = _safe_cfg_int("hidden_size", 2816) // max(1, _safe_cfg_int("num_attention_heads", 16))
        base_d = _safe_cfg_int("head_dim", fallback_d)
        glob_d = _safe_cfg_int("global_head_dim", base_d)

        for li in range(self.loop_start, self.loop_end + 1):
            is_global = bool(layer_types is not None and li < len(layer_types) and layer_types[li] == "full_attention")
            if per_layer_cfg is not None and li < len(per_layer_cfg):
                l_cfg = per_layer_cfg[li]
                h_kv = int(getattr(l_cfg, "num_key_value_heads", glob_h_kv if is_global else base_h_kv))
                d_head = int(getattr(l_cfg, "head_dim", glob_d if is_global else base_d))
            else:
                h_kv = glob_h_kv if is_global else base_h_kv
                d_head = glob_d if is_global else base_d
            if self.mode == "conformal_2x2":
                if d_head % 2 != 0:
                    raise ValueError(f"head_dim={d_head} at L{li} must be even for conformal_2x2")
                self.k_scale[str(li)] = nn.Parameter(torch.ones(1, h_kv, 1, d_head // 2, dtype=torch.float32))
                self.k_ortho[str(li)] = nn.Parameter(torch.zeros(1, h_kv, 1, d_head // 2, dtype=torch.float32))
                self.v_scale[str(li)] = nn.Parameter(torch.ones(1, h_kv, 1, d_head, dtype=torch.float32))
            else:
                self.k_scale[str(li)] = nn.Parameter(torch.ones(1, h_kv, 1, 1, dtype=torch.float32))
                self.k_ortho[str(li)] = nn.Parameter(torch.zeros(1, h_kv, 1, 1, dtype=torch.float32))
                self.v_scale[str(li)] = nn.Parameter(torch.ones(1, h_kv, 1, 1, dtype=torch.float32))

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward_key(self, k_rope: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Apply RoPE-commutative conformal-orthogonal transform `Gamma_K` to already-rotated `k_rope`."""
        key = str(int(layer_idx))
        a = self.k_scale[key].to(device=k_rope.device, dtype=torch.float32)
        b = self.k_ortho[key].to(device=k_rope.device, dtype=torch.float32)
        kf = k_rope.float()

        if self.mode == "per_head_scalar" and self.rope_layout == "rotate_half":
            out = a * kf + b * self._rotate_half(kf)
            return out.to(dtype=k_rope.dtype)

        if self.rope_layout == "rotate_half":
            k1, k2 = kf.chunk(2, dim=-1)
            y1 = a * k1 - b * k2
            y2 = b * k1 + a * k2
            return torch.cat((y1, y2), dim=-1).to(dtype=k_rope.dtype)

        # Interleaved (2m, 2m+1) frequency planes
        k_even = kf[..., 0::2]
        k_odd = kf[..., 1::2]
        y_even = a * k_even - b * k_odd
        y_odd = b * k_even + a * k_odd
        return torch.stack((y_even, y_odd), dim=-1).flatten(-2).to(dtype=k_rope.dtype)

    def forward_value(self, v: torch.Tensor, layer_idx: int) -> torch.Tensor:
        key = str(int(layer_idx))
        vs = self.v_scale[key].to(device=v.device, dtype=torch.float32)
        return (vs * v.float()).to(dtype=v.dtype)

    def forward_kv(
        self,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_key(k_rope, layer_idx), self.forward_value(v, layer_idx)

    def forward_on_skipped_step(self, main_cache: Any, pass2_cache: Any, q_len: int = 1) -> None:
        """Zero-FLOP attention/MoE KV forwarding: advance `pass2_cache` by `q_len` from `main_cache` (`0` holes)."""
        q_len = int(q_len)
        if q_len <= 0:
            return
        for li in range(self.loop_start, self.loop_end + 1):
            src_lyr = main_cache.layers[li]
            src_k = getattr(src_lyr, "keys", None)
            src_v = getattr(src_lyr, "values", None)
            if src_k is None or src_v is None:
                continue
            take_n = min(q_len, int(src_k.shape[-2]))
            k_p1 = src_k[..., -take_n:, :]
            v_p1 = src_v[..., -take_n:, :]
            k_fwd, v_fwd = self.forward_kv(k_p1, v_p1, li)
            pass2_cache.update(k_fwd, v_fwd, li)
            # In transformers 5.x, DynamicSlidingWindowLayer caps physical keys at
            # `sliding_window - 1` (e.g. 1023) while tracking logical `cumulative_length` (e.g. 1024+).
            # Sync pass2_cache's logical sequence length to match main_cache exactly.
            main_cum = int(main_cache.get_seq_length(li))
            dst_lyr = pass2_cache.layers[li]
            if hasattr(dst_lyr, "cumulative_length") and int(dst_lyr.cumulative_length) < main_cum:
                dst_lyr.cumulative_length = main_cum
            if hasattr(dst_lyr, "_seen_tokens") and int(dst_lyr._seen_tokens) < main_cum:
                dst_lyr._seen_tokens = main_cum

    def prefill_scatter_pass2_kv(
        self,
        main_cache: Any,
        pass2_cache: Any,
        active_mask: torch.Tensor,
        exact_k_dict: dict[int, torch.Tensor],
        exact_v_dict: dict[int, torch.Tensor],
    ) -> None:
        """Populate `pass2_cache` for full prefill via `B-KV1`, then scatter exact Pass-2 KVs at `active_mask`."""
        mask_bool = active_mask.bool()
        if mask_bool.ndim == 1:
            mask_bool = mask_bool.unsqueeze(0)
        bsz, seq_len = mask_bool.shape

        main_len = int(main_cache.get_seq_length(self.loop_end))
        p2_len = int(pass2_cache.get_seq_length(self.loop_end))
        if p2_len < main_len:
            self.forward_on_skipped_step(main_cache, pass2_cache, q_len=main_len - p2_len)

        if not bool(mask_bool.any().item()):
            return

        for li in range(self.loop_start, self.loop_end + 1):
            if li not in exact_k_dict or li not in exact_v_dict:
                continue
            dst_lyr = pass2_cache.layers[li]
            dst_k = getattr(dst_lyr, "keys", None)
            dst_v = getattr(dst_lyr, "values", None)
            if dst_k is None or dst_v is None:
                continue

            ek = exact_k_dict[li].to(device=dst_k.device, dtype=dst_k.dtype)
            ev = exact_v_dict[li].to(device=dst_v.device, dtype=dst_v.dtype)
            phys_len = int(dst_k.shape[-2])
            tail_start = max(0, phys_len - seq_len)
            visible_offset = max(0, seq_len - phys_len)

            for b in range(bsz):
                act_idx = torch.nonzero(mask_bool[b], as_tuple=False).squeeze(-1)
                if act_idx.numel() == 0:
                    continue
                # Filter to indices that remain inside the physical (possibly sliding-capped) cache tail
                keep = act_idx >= visible_offset
                if not bool(keep.any().item()):
                    continue
                vis_act = act_idx[keep]
                dst_pos = (vis_act - visible_offset + tail_start).to(device=dst_k.device)
                if ek.shape[-2] == seq_len:
                    src_k = ek[b, :, vis_act.to(device=ek.device), :]
                    src_v = ev[b, :, vis_act.to(device=ev.device), :]
                else:
                    src_sel = torch.nonzero(keep, as_tuple=False).squeeze(-1).to(device=ek.device)
                    src_k = ek[b, :, src_sel, :]
                    src_v = ev[b, :, src_sel, :]
                dst_k[b, :, dst_pos, :] = src_k
                dst_v[b, :, dst_pos, :] = src_v


# ---------------------------------------------------------------------------
# 4. LatentDeltaSpeculator (g_phi / hat_F_phi)
# ---------------------------------------------------------------------------


class LatentDeltaSpeculator(nn.Module):
    """Low-rank GeGLU latent multi-pass residual speculator + detached curvature/rejection risk head.

    - Dual FP32 RMSNorm on `(h_entry, h_prev - h_entry)`
    - Optional multi-pass step embedding `e_step(k)` (`max_passes=4`)
    - GeGLU bottleneck (`rank=96` default or configurable `256`)
    - **Zero-initialized** `out_proj` (strictly `0.0` delta at Step 0)
    - Detached-input scalar risk head `s_t = sigmoid(conf_head(z.detach()))`
    """

    def __init__(
        self,
        hidden_size: int = 2816,
        rank: int = 96,
        *,
        max_passes: int = 4,
        step_emb_dim: int = 32,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.max_passes = int(max_passes)
        self.step_emb_dim = int(step_emb_dim)
        self.eps = float(eps)

        self.norm_entry = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        self.norm_delta = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        self.step_emb: nn.Embedding | None = (
            nn.Embedding(self.max_passes + 1, self.step_emb_dim) if self.step_emb_dim > 0 else None
        )
        in_dim = self.hidden_size * 2 + self.step_emb_dim
        self.in_gate_up = nn.Linear(in_dim, self.rank * 2, bias=False)
        self.out_proj = nn.Linear(self.rank, self.hidden_size, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.conf_head = nn.Sequential(
            nn.Linear(self.rank, 64, bias=True),
            nn.SiLU(),
            nn.Linear(64, 1, bias=True),
        )

    def forward(
        self,
        h_entry: torch.Tensor,
        h_prev: torch.Tensor,
        pass_idx: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        param_dev = self.norm_entry.device
        param_dt = self.in_gate_up.weight.dtype
        e_f = h_entry.to(device=param_dev, dtype=torch.float32)
        d_f = h_prev.to(device=param_dev, dtype=torch.float32) - e_f

        ne = e_f * torch.rsqrt(e_f.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_entry
        nd = d_f * torch.rsqrt(d_f.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_delta

        parts = [ne, nd]
        if self.step_emb is not None:
            clamped_k = max(0, min(int(pass_idx), self.max_passes))
            step_vec = self.step_emb.weight[clamped_k].float()
            step_exp = step_vec.view(*([1] * (ne.ndim - 1)), self.step_emb_dim).expand(*ne.shape[:-1], self.step_emb_dim)
            parts.append(step_exp)

        cat_in = torch.cat(parts, dim=-1).to(dtype=param_dt)
        g, u = self.in_gate_up(cat_in).chunk(2, dim=-1)
        z = F.gelu(g, approximate="tanh") * u
        delta_pred = self.out_proj(z).to(device=h_entry.device, dtype=h_entry.dtype)
        s_prob = torch.sigmoid(self.conf_head(z.detach()).float()).squeeze(-1).to(device=h_entry.device)
        return delta_pred, s_prob

    def predict_trajectory(
        self,
        h_entry: torch.Tensor,
        h_pass1: torch.Tensor,
        alpha_gate: torch.Tensor,
        num_passes: int = 2,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Predict speculative multi-pass trajectory `[hat_h^(2), ..., hat_h^(K)]` and per-pass risk scores."""
        if num_passes < 2:
            return [], []
        h_cur = h_pass1
        traj: list[torch.Tensor] = []
        risks: list[torch.Tensor] = []
        for k in range(2, int(num_passes) + 1):
            delta_pred, s_prob = self.forward(h_entry, h_cur, pass_idx=k)
            gate_src = alpha_gate[k - 2] if alpha_gate.ndim >= 2 else alpha_gate
            gate = torch.tanh(gate_src.to(device=h_cur.device, dtype=torch.float32))
            h_next = (h_cur.float() + gate * delta_pred.float()).to(dtype=h_entry.dtype)
            traj.append(h_next)
            risks.append(s_prob)
            h_cur = h_next
        return traj, risks

    @staticmethod
    def compute_curvature_score(
        h_prev: torch.Tensor,
        h_pred: torch.Tensor,
        s_prob: torch.Tensor,
        *,
        gamma_flux: float = 0.5,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Composite latent flux & curvature criterion `chi_t^(k)` (IEEE Section IV-A.2)."""
        prev_f = h_prev.float()
        pred_f = h_pred.float()
        rel_flux = (pred_f - prev_f).norm(dim=-1) / (prev_f.norm(dim=-1) + eps)
        # Squash unbounded relative flux cleanly into [0, 1) via x / (1 + x) or clamp
        flux_bounded = rel_flux / (1.0 + rel_flux)
        return float(gamma_flux) * flux_bounded + (1.0 - float(gamma_flux)) * s_prob.float()

    def save_safetensors(self, path: str | Path) -> int:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        writer = StreamingSafetensorsWriter(dst)
        for name, tensor in self.state_dict().items():
            writer.add_tensor(name, tensor.detach().cpu())
        nbytes = writer.finalize()
        atomic_write_json(
            dst.with_suffix(".config.json"),
            {
                "hidden_size": self.hidden_size,
                "rank": self.rank,
                "max_passes": self.max_passes,
                "step_emb_dim": self.step_emb_dim,
                "eps": self.eps,
            },
        )
        return nbytes

    @classmethod
    def load_safetensors(
        cls,
        path: str | Path,
        *,
        device: torch.device | str = "cpu",
    ) -> LatentDeltaSpeculator:
        from safetensors import safe_open

        src = Path(path)
        cfg = json.loads(src.with_suffix(".config.json").read_text(encoding="utf-8"))
        mod = cls(**cfg).to(device=device)
        sd = mod.state_dict()
        with safe_open(str(src), framework="pt", device="cpu") as sf:
            with torch.no_grad():
                for k in sf.keys():
                    if k in sd:
                        sd[k].copy_(sf.get_tensor(k).to(device=sd[k].device, dtype=sd[k].dtype))
        return mod


# ---------------------------------------------------------------------------
# 5. SinkhornMHCPicardMixer (IEEE Proposition 1 + Loop60 M2/M3/M4)
# ---------------------------------------------------------------------------


@dataclass
class PicardVerifyResult:
    """Telemetry and fixed-point trajectory returned by `SinkhornMHCPicardMixer.picard_parallel_verify`."""

    final_trajectory: torch.Tensor  # [K, *state_shape]
    final_state: torch.Tensor       # [*state_shape]
    iters_used: int
    converged: bool
    residual_history: list[float] = field(default_factory=list)
    contraction_factor: float = 0.0
    parallel_calls: int = 0


class SinkhornMHCPicardMixer(nn.Module):
    """Birkhoff doubly-stochastic `mHC` mixer + pass-axis batched parallel Picard fixed-point verifier.

    Enforces:
    - Log-space Sinkhorn-Knopp projection onto the Birkhoff polytope `B_m` (`row_sums == 1`,
      `col_sums == 1`, spectral norm `||M||_2 <= 1`).
    - Non-expansive RMS ball projection `RMS(h_tilde) <= RMS(h_entry)` (`Loop60 M2/M3`).
    - `[0, 1]` convex residual gating (`Loop60 M4`).
    - Batched `(K - 1)`-pass parallel Picard verification (IEEE Proposition 1).
    """

    def __init__(
        self,
        num_streams: int = 2,
        hidden_size: int = 2816,
        *,
        max_passes: int = 4,
        sinkhorn_iters: int = 16,
        tau: float = 1.0,
        diag_init: float = 8.0,
    ) -> None:
        super().__init__()
        self.num_streams = int(num_streams)
        self.hidden_size = int(hidden_size)
        self.max_passes = int(max_passes)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.tau = float(tau)

        eye_init = float(diag_init) * torch.eye(self.num_streams, dtype=torch.float32)
        self.mix_logits = nn.Parameter(
            eye_init.unsqueeze(0).repeat(max(1, self.max_passes - 1), 1, 1).clone()
        )
        # Convex [0, 1] gate parameter initialized at 0.0 (zero-shock identity on Step 0)
        self.convex_gates = nn.Parameter(
            torch.zeros(max(1, self.max_passes - 1), self.hidden_size, dtype=torch.float32)
        )

    @staticmethod
    def sinkhorn_knopp(
        logits: torch.Tensor,
        iters: int = 16,
        tau: float = 1.0,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Project square matrix `logits` onto Birkhoff polytope `B_m` using overflow-safe log-space Sinkhorn."""
        log_m = logits.float() / max(float(tau), eps)
        for _ in range(max(1, int(iters))):
            log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
            log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
        return torch.exp(log_m)

    def get_birkhoff_matrix(self, pass_idx: int = 2) -> torch.Tensor:
        idx = max(0, min(int(pass_idx) - 2, self.mix_logits.shape[0] - 1))
        return self.sinkhorn_knopp(self.mix_logits[idx], iters=self.sinkhorn_iters, tau=self.tau)

    def mix_streams(self, streams: torch.Tensor, pass_idx: int = 2) -> torch.Tensor:
        """Mix multi-stream state `[..., num_streams, D]` with doubly-stochastic `M in B_m`."""
        mat = self.get_birkhoff_matrix(pass_idx).to(device=streams.device, dtype=torch.float32)
        mixed = torch.einsum("ij,...jd->...id", mat, streams.float())
        return mixed.to(dtype=streams.dtype)

    @staticmethod
    def clamp_rms_ball(
        h_tilde: torch.Tensor,
        h_entry: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Non-expansive RMS ball projection enforcing `RMS(h_tilde) <= RMS(h_entry)`."""
        e_rms = h_entry.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
        t_rms = h_tilde.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
        scale = torch.minimum(torch.ones_like(t_rms), e_rms / t_rms)
        return (h_tilde.float() * scale).to(dtype=h_tilde.dtype)

    @staticmethod
    def convex_residual_merge(
        h_prev: torch.Tensor,
        h_new: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        """Convex `[0, 1]` combination `(1 - g) * h_prev + g * h_new` preventing spectral blow-up."""
        g = gate.to(device=h_prev.device, dtype=torch.float32).clamp(0.0, 1.0)
        merged = (1.0 - g) * h_prev.float() + g * h_new.float()
        return merged.to(dtype=h_prev.dtype)

    def picard_parallel_verify(
        self,
        h_entry: torch.Tensor,
        h_init_traj: torch.Tensor | Sequence[torch.Tensor],
        step_fn: Callable[..., torch.Tensor],
        *,
        max_picard_iters: int = 3,
        tol: float = 1e-3,
        enforce_rms_ball: bool = True,
    ) -> PicardVerifyResult:
        """Execute batched `(K - 1)`-pass parallel Picard fixed-point verification (IEEE Proposition 1).

        Args:
            h_entry: Anchor entry state `h^(0)` of shape `[B, ...]`.
            h_init_traj: Tensor `[K, B, ...]` or list of `K` tensors `[h^(1), hat_h^(2), ..., hat_h^(K)]`
                where index `0` is the exact Pass-1 output `h^(1)`.
            step_fn: Callable taking either `(h_entry_batched, h_prev_batched, pass_indices)` or
                `(h_entry_batched, h_prev_batched)` where the leading dimension batches all `K - 1`
                passes together (`[(K - 1) * B, ...]`).
        """
        if isinstance(h_init_traj, torch.Tensor):
            traj = h_init_traj.clone()
        else:
            traj = torch.stack([t.clone() for t in h_init_traj], dim=0)

        num_passes = int(traj.shape[0])
        if num_passes < 2:
            return PicardVerifyResult(
                final_trajectory=traj,
                final_state=traj[-1],
                iters_used=0,
                converged=True,
                residual_history=[0.0],
                contraction_factor=0.0,
                parallel_calls=0,
            )

        k_minus_1 = num_passes - 1
        state_shape = traj.shape[1:]
        bsz = int(state_shape[0])
        tail_shape = state_shape[1:]

        # Detect whether `step_fn` accepts a 3rd `pass_indices` argument
        try:
            sig = inspect.signature(step_fn)
            params = list(sig.parameters.values())
            accepts_pass_idx = (
                len(params) >= 3
                or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            )
        except (TypeError, ValueError):
            accepts_pass_idx = False

        h_entry_rep = h_entry.unsqueeze(0).expand(k_minus_1, *state_shape).reshape(k_minus_1 * bsz, *tail_shape)
        pass_ids = torch.arange(2, num_passes + 1, device=h_entry.device, dtype=torch.long).repeat_interleave(bsz)

        residual_history: list[float] = []
        converged = False
        parallel_calls = 0

        for it in range(1, max(1, int(max_picard_iters)) + 1):
            prev_inputs = traj[:-1].reshape(k_minus_1 * bsz, *tail_shape)
            if accepts_pass_idx:
                raw_next = step_fn(h_entry_rep, prev_inputs, pass_ids)
            else:
                raw_next = step_fn(h_entry_rep, prev_inputs)
            parallel_calls += 1

            next_states = raw_next.reshape(k_minus_1, *state_shape)
            if enforce_rms_ball:
                next_states = self.clamp_rms_ball(
                    next_states,
                    h_entry.unsqueeze(0).expand_as(next_states),
                )

            diff_norm = (next_states.float() - traj[1:].float()).flatten(1).norm(dim=-1)
            ref_norm = next_states.float().flatten(1).norm(dim=-1).clamp_min(1e-6)
            rel_err = float((diff_norm / ref_norm).max().item())
            residual_history.append(rel_err)

            traj = torch.cat([traj[:1], next_states], dim=0)
            if rel_err <= float(tol):
                converged = True
                break

        contraction = 0.0
        if len(residual_history) >= 2 and residual_history[0] > 1e-12:
            ratios = [
                residual_history[i] / max(residual_history[i - 1], 1e-12)
                for i in range(1, len(residual_history))
            ]
            contraction = float(sum(ratios) / len(ratios))
        elif len(residual_history) == 1:
            contraction = float(residual_history[0])

        return PicardVerifyResult(
            final_trajectory=traj,
            final_state=traj[-1],
            iters_used=parallel_calls,
            converged=converged,
            residual_history=residual_history,
            contraction_factor=contraction,
            parallel_calls=parallel_calls,
        )


# ---------------------------------------------------------------------------
# 6. Zero-Recompute 18-Layer Suffix Verification & Route A Decoder
# ---------------------------------------------------------------------------


class _LoopMaskProxyCache:
    """Proxy cache presenting exact length `base_len_T` to HF `create_*_causal_mask` helpers.

    Because `pass2_cache.layers[0]` is uninitialized (`get_seq_length(0) == 0`) while
    `main_cache.layers[0]` is already at `base_len_T + m` during 18-layer verification,
    mask builders must query initialized loop layers (`loop_start` sliding, `loop_end` global).
    """

    def __init__(
        self,
        pass2_cache: Any,
        text_config: Any,
        *,
        base_len_T: int,
        loop_start: int,
        loop_end: int,
    ) -> None:
        self._p2 = pass2_cache
        self._base_len = int(base_len_T)
        self._loop_start = int(loop_start)
        self._loop_end = int(loop_end)
        self._layer_types = list(getattr(text_config, "layer_types", []))
        self._first_sliding = loop_start
        for li in range(loop_start, loop_end + 1):
            if li < len(self._layer_types) and self._layer_types[li] == "sliding_attention":
                self._first_sliding = li
                break
        if hasattr(pass2_cache, "layers") and len(pass2_cache.layers) > max(self._first_sliding, self._loop_end):
            p2_layers = pass2_cache.layers
            self.layers = [
                p2_layers[self._loop_end]
                if (i < len(self._layer_types) and self._layer_types[i] == "full_attention")
                else p2_layers[self._first_sliding]
                for i in range(len(p2_layers))
            ]

    def __len__(self) -> int:
        return len(self._p2) if hasattr(self._p2, "__len__") else len(self._layer_types)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._base_len

    def get_max_cache_shape(self, layer_idx: int = 0) -> int | None:
        if hasattr(self._p2, "get_max_cache_shape"):
            li = self._resolve_layer(layer_idx)
            return self._p2.get_max_cache_shape(li)
        return None

    def _resolve_layer(self, layer_idx: int) -> int:
        if 0 <= layer_idx < len(self._layer_types) and self._layer_types[layer_idx] == "full_attention":
            return self._loop_end
        return self._first_sliding

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> tuple[int, int]:
        li = self._resolve_layer(layer_idx)
        if hasattr(self._p2, "get_mask_sizes"):
            return self._p2.get_mask_sizes(cache_position, li)
        return self._base_len + int(cache_position.shape[0]), 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._p2, name)


def _resolve_lm_and_head(model: nn.Module) -> tuple[Any, nn.Module]:
    lm = getattr(getattr(model, "model", model), "language_model", None)
    if lm is None:
        lm = model
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise ValueError("Could not locate `lm_head` on target Gemma-4 model.")
    return lm, lm_head


def apply_gemma4_softcap(raw_logits: torch.Tensor, text_config: Any) -> torch.Tensor:
    softcap = float(getattr(text_config, "final_logit_softcapping", 30.0) or 0.0)
    logits_f32 = raw_logits.float()
    if softcap > 0.0:
        return softcap * torch.tanh(logits_f32 / softcap)
    return logits_f32


def logits_to_filtered_probs(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Convert `[..., V]` logits to strictly normalized FP32 probabilities under `(temperature, top_p)`."""
    if temperature <= 0.0:
        idx = logits.argmax(dim=-1, keepdim=True)
        probs = torch.zeros_like(logits, dtype=torch.float32)
        probs.scatter_(-1, idx, 1.0)
        return probs

    scaled = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(scaled, float("-inf"))
        filtered.scatter_(-1, sorted_indices, sorted_logits)
        scaled = filtered
    probs = torch.softmax(scaled, dim=-1)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def verify_18_layers_from_cached_stem(
    lm: Any,
    lm_head: nn.Module,
    ctrl: TweakedGemma4MiddleLoopController,
    h_entry_buf: torch.Tensor,
    h_pass1_buf: torch.Tensor,
    per_layer_inputs_buf: torch.Tensor | None,
    main_cache: Any,
    base_len_T: int,
    post_loop_sliding_snap: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Zero-recompute 18-layer suffix verification (`-57.1%` layers, `0` double-append).

    Precondition:
    - `main_cache[0..loop_end]` already holds exact KV length `base_len_T + m` from draft Pass-1.
    - `main_cache[loop_end+1..n_total-1]` holds draft KV length `base_len_T + m` (cropped back to `base_len_T` here).
    - `pass2_cache[loop_start..loop_end]` holds exact committed KV length `base_len_T`.

    Postcondition:
    - `main_cache[0..n_total-1]` and `pass2_cache[loop_start..loop_end]` are strictly aligned at `base_len_T + m`.
    - Returns softcapped FP32 target logits `[B, m, V]` identical to a full 42-layer forward.
    """
    from transformers.models.gemma4 import modeling_gemma4 as mg

    l_start = int(ctrl.loop_start)
    l_end = int(ctrl.loop_end)
    n_total = int(lm.config.num_hidden_layers)
    m = int(h_entry_buf.shape[1])
    dev = h_entry_buf.device

    pass2_cache = getattr(main_cache, "_gemma41_pass2_cache", None)
    if pass2_cache is None and int(base_len_T) == 0:
        from .middle_layer_loop import _create_pass2_dynamic_cache, _install_pass2_cache_proxy

        _install_pass2_cache_proxy(main_cache)
        pass2_cache = _create_pass2_dynamic_cache(main_cache, lm.config)
        setattr(main_cache, "_gemma41_pass2_cache", pass2_cache)
    if pass2_cache is None:
        raise AssertionError("Missing _gemma41_pass2_cache before 18L verify")
    cur_p2_len = int(pass2_cache.get_seq_length(l_end))
    if cur_p2_len != int(base_len_T):
        raise AssertionError(
            f"Expected pass2_cache length {base_len_T} before 18L verify, got {cur_p2_len}"
        )

    # 1. Crop ONLY post-loop layers `L{l_end+1}..L{n_total-1}` from `base_len_T + m` back to `base_len_T`
    DualLoopCacheManager.crop_layer_range(
        main_cache,
        range(l_end + 1, n_total),
        target_seq_len=int(base_len_T),
        cur_seq_len=int(base_len_T) + m,
        sliding_snap=post_loop_sliding_snap,
    )

    # 2. Build exact positions & explicit 4D additive causal/sliding masks for `[base_len_T .. base_len_T + m - 1]`
    #    (avoids transformers 5.x `isinstance(cache, Cache)` dropping proxy caches and misaligning causal diagonals!)
    pos_ids = (torch.arange(m, device=dev, dtype=torch.long) + int(base_len_T)).unsqueeze(0).expand(
        h_entry_buf.shape[0], m
    )
    sw = int(getattr(lm.config, "sliding_window", 1024) or 1024)
    total_kv_len = int(base_len_T) + m

    def _phys_len_after_append(cache_obj: Any, layer_indices: range) -> tuple[int, int]:
        full_phys = total_kv_len
        slide_phys = total_kv_len
        if hasattr(cache_obj, "layers"):
            for li in layer_indices:
                lt_i = lm.config.layer_types[li]
                lyr_i = cache_obj.layers[li]
                k_prev = getattr(lyr_i, "keys", None)
                prev_n = int(k_prev.shape[-2]) if k_prev is not None else 0
                if lt_i == "full_attention":
                    full_phys = prev_n + m
                else:
                    slide_phys = prev_n + m
        return full_phys, slide_phys

    p2_full_phys, p2_slide_phys = _phys_len_after_append(pass2_cache, range(l_start, l_end + 1))
    post_full_phys, post_slide_phys = _phys_len_after_append(main_cache, range(l_end + 1, n_total))

    masks_p2 = {
        "full_attention": _build_compacted_causal_mask(
            pos_ids, total_kv_len, p2_full_phys, sliding_window=None, dtype=h_entry_buf.dtype
        ),
        "sliding_attention": _build_compacted_causal_mask(
            pos_ids, total_kv_len, p2_slide_phys, sliding_window=sw, dtype=h_entry_buf.dtype
        ),
    }
    masks_post = {
        "full_attention": _build_compacted_causal_mask(
            pos_ids, total_kv_len, post_full_phys, sliding_window=None, dtype=h_entry_buf.dtype
        ),
        "sliding_attention": _build_compacted_causal_mask(
            pos_ids, total_kv_len, post_slide_phys, sliding_window=sw, dtype=h_entry_buf.dtype
        ),
    }
    pos_emb = {lt: lm.rotary_emb(h_entry_buf, pos_ids, lt) for lt in lm.unique_layer_types}

    # 3. Parallel Pass 2 through `L{l_start}..L{l_end}`: advances `pass2_cache` `T -> T + m`
    h_p2 = ctrl.adapter.prepare_pass2_entry(h_entry_buf, h_pass1_buf)
    shared_kv_p2 = mg.KVSharingDict()
    with ctrl.pass2_router_context():
        for i in range(l_start, l_end + 1):
            pli = per_layer_inputs_buf[:, :, i, :] if per_layer_inputs_buf is not None else None
            lt = lm.config.layer_types[i]
            h_p2 = lm.layers[i](
                h_p2,
                pli,
                shared_kv_states=shared_kv_p2,
                position_embeddings=pos_emb[lt],
                attention_mask=masks_p2[lt],
                position_ids=pos_ids,
                cache=pass2_cache,
            )

    # 4. Merge & run post-loop `L{l_end+1}..L{n_total-1}`: restores `main_cache[l_end+1..]` `T -> T + m`
    h_cur = ctrl.adapter.merge_pass2_output(h_pass1_buf, h_p2)
    shared_kv_post = mg.KVSharingDict()
    for i in range(l_end + 1, n_total):
        pli = per_layer_inputs_buf[:, :, i, :] if per_layer_inputs_buf is not None else None
        lt = lm.config.layer_types[i]
        h_cur = lm.layers[i](
            h_cur,
            pli,
            shared_kv_states=shared_kv_post,
            position_embeddings=pos_emb[lt],
            attention_mask=masks_post[lt],
            position_ids=pos_ids,
            cache=main_cache,
        )

    DualLoopCacheManager.assert_sync_invariant(main_cache, l_start, l_end)
    raw_logits = lm_head(lm.norm(h_cur))
    return apply_gemma4_softcap(raw_logits, lm.config)


class SelfSpeculativeLoopDecoder:
    """Route A lossless self-speculative decoder using Pass-1 (+ optional `g_phi`) draft and 18L verify."""

    def __init__(
        self,
        model: nn.Module,
        ctrl: TweakedGemma4MiddleLoopController,
        *,
        speculator: LatentDeltaSpeculator | None = None,
        gamma: int = 4,
        draft_conf_threshold: float = 0.0,
        risk_threshold: float = 0.45,
    ) -> None:
        self.model = model
        self.lm, self.lm_head = _resolve_lm_and_head(model)
        self.ctrl = ctrl
        self.speculator = speculator
        self.gamma = max(1, int(gamma))
        self.draft_conf_threshold = float(draft_conf_threshold)
        self.risk_threshold = float(risk_threshold)

    @torch.no_grad()
    def _draft_single_token_30l(
        self,
        token_id: torch.Tensor,
        main_cache: Any,
        pos_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
        """Run 30L Pass-1 (+ optional `g_phi`) draft step, advancing `main_cache` by 1 while leaving `pass2_cache` untouched."""
        from transformers.models.gemma4 import modeling_gemma4 as mg

        lm = self.lm
        l_start = int(self.ctrl.loop_start)
        l_end = int(self.ctrl.loop_end)
        n_total = int(lm.config.num_hidden_layers)

        inputs_embeds = lm.embed_tokens(token_id)
        per_layer_inputs = None
        if getattr(lm, "hidden_size_per_layer_input", 0):
            per_layer_inputs = lm.get_per_layer_inputs(token_id, inputs_embeds)
            per_layer_inputs = lm.project_per_layer_inputs(inputs_embeds, per_layer_inputs)

        pos_ids = torch.full(
            (token_id.shape[0], 1),
            int(pos_offset),
            device=token_id.device,
            dtype=torch.long,
        )
        mask_kw = {
            "config": lm.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": None,
            "cache": main_cache,
            "position_ids": pos_ids,
        }
        masks = {
            "full_attention": mg.create_causal_mask(**mask_kw),
            "sliding_attention": mg.create_sliding_window_causal_mask(**mask_kw),
        }
        pos_emb = {lt: lm.rotary_emb(inputs_embeds, pos_ids, lt) for lt in lm.unique_layer_types}
        shared_kv = mg.KVSharingDict()

        h = inputs_embeds
        for i in range(0, l_start):
            pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            lt = lm.config.layer_types[i]
            h = lm.layers[i](
                h,
                pli,
                shared_kv_states=shared_kv,
                position_embeddings=pos_emb[lt],
                attention_mask=masks[lt],
                position_ids=pos_ids,
                cache=main_cache,
            )
        h_entry = h

        h_pass1 = h_entry
        for i in range(l_start, l_end + 1):
            pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            lt = lm.config.layer_types[i]
            h_pass1 = lm.layers[i](
                h_pass1,
                pli,
                shared_kv_states=shared_kv,
                position_embeddings=pos_emb[lt],
                attention_mask=masks[lt],
                position_ids=pos_ids,
                cache=main_cache,
            )

        risk_val = 0.0
        if self.speculator is not None:
            delta_pred, s_prob = self.speculator(h_entry, h_pass1, pass_idx=2)
            h_post_in = self.ctrl.adapter.merge_pass2_output(h_pass1, h_pass1 + delta_pred)
            risk_val = float(s_prob.mean().item())
        else:
            h_post_in = h_pass1

        h_out = h_post_in
        for i in range(l_end + 1, n_total):
            pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            lt = lm.config.layer_types[i]
            h_out = lm.layers[i](
                h_out,
                pli,
                shared_kv_states=shared_kv,
                position_embeddings=pos_emb[lt],
                attention_mask=masks[lt],
                position_ids=pos_ids,
                cache=main_cache,
            )

        draft_logits = apply_gemma4_softcap(self.lm_head(lm.norm(h_out)), lm.config)
        return draft_logits, h_entry, h_pass1, per_layer_inputs, risk_val

    @torch.no_grad()
    def step_speculative(
        self,
        anchor_id: torch.Tensor,
        main_cache: Any,
        *,
        gamma: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute one draft-plus-18L-verify round, returning `(accepted_seq, next_anchor, stats)`."""
        l_start = int(self.ctrl.loop_start)
        l_end = int(self.ctrl.loop_end)
        n_total = int(self.lm.config.num_hidden_layers)
        sw = int(getattr(self.lm.config, "sliding_window", 1024) or 1024)
        steps = max(1, int(gamma if gamma is not None else self.gamma))

        base_len_T = DualLoopCacheManager.assert_sync_invariant(main_cache, l_start, l_end)
        p2_cache = getattr(main_cache, "_gemma41_pass2_cache")

        # 1. Pre-draft sliding-window snapshots (post-loop for 18L verify + full caches for rollback)
        snap_post = DualLoopCacheManager.snapshot_sliding_eviction(
            main_cache, range(l_end + 1, n_total), base_len_T, steps, sw=sw
        )
        snap_main = DualLoopCacheManager.snapshot_sliding_eviction(
            main_cache, range(n_total), base_len_T, steps, sw=sw
        )
        snap_p2 = DualLoopCacheManager.snapshot_sliding_eviction(
            p2_cache, range(l_start, l_end + 1), base_len_T, steps, sw=sw
        )

        # 2. Fast 30L drafting for `m <= steps` tokens
        h_entries: list[torch.Tensor] = []
        h_pass1s: list[torch.Tensor] = []
        plis: list[torch.Tensor] = []
        draft_ids: list[torch.Tensor] = []
        draft_probs: list[torch.Tensor] = []

        cur_input = anchor_id
        for j in range(steps):
            d_logits, h_e, h_p1, pli, risk = self._draft_single_token_30l(
                cur_input, main_cache=main_cache, pos_offset=base_len_T + j
            )
            h_entries.append(h_e)
            h_pass1s.append(h_p1)
            if pli is not None:
                plis.append(pli)

            q_j = logits_to_filtered_probs(d_logits[:, 0, :], temperature=temperature, top_p=top_p)
            if temperature <= 0.0:
                d_tok = d_logits[:, 0, :].argmax(dim=-1, keepdim=True)
            else:
                d_tok = torch.multinomial(q_j, num_samples=1, generator=generator)

            draft_ids.append(d_tok)
            draft_probs.append(q_j)
            cur_input = d_tok

            if eos_token_id is not None and int(d_tok[0, 0].item()) == int(eos_token_id):
                break
            if self.speculator is not None and risk > self.risk_threshold:
                break
            if self.draft_conf_threshold > 0.0 and float(q_j.max().item()) < self.draft_conf_threshold:
                break

        m = len(draft_ids)
        h_entry_buf = torch.cat(h_entries, dim=1)
        h_pass1_buf = torch.cat(h_pass1s, dim=1)
        pli_buf = torch.cat(plis, dim=1) if plis else None

        # 3. Zero-recompute 18-layer verification (`T -> T + m`)
        target_logits = verify_18_layers_from_cached_stem(
            self.lm,
            self.lm_head,
            self.ctrl,
            h_entry_buf,
            h_pass1_buf,
            pli_buf,
            main_cache,
            base_len_T,
            snap_post,
        )

        # 4. Lossless rejection sampling over `j = 0 .. m - 1`
        rejected_at: int | None = None
        correction_tok: torch.Tensor | None = None
        for j in range(m):
            d_tok = draft_ids[j]
            if temperature <= 0.0:
                t_tok = target_logits[:, j, :].argmax(dim=-1, keepdim=True)
                if not torch.equal(d_tok, t_tok):
                    rejected_at = j
                    correction_tok = t_tok
                    break
            else:
                p_j = logits_to_filtered_probs(target_logits[:, j, :], temperature=temperature, top_p=top_p)
                q_j = draft_probs[j]
                d_idx = int(d_tok[0, 0].item())
                q_d = float(q_j[0, d_idx].item())
                p_d = float(p_j[0, d_idx].item())
                accept_p = min(1.0, p_d / q_d) if q_d > 0.0 else 0.0
                u = float(torch.rand((), generator=generator, device="cpu").item())
                if u > accept_p:
                    rejected_at = j
                    res = (p_j - q_j).clamp_min(0.0)
                    res_sum = float(res.sum().item())
                    if res_sum > 1e-12:
                        res = res / res_sum
                        correction_tok = torch.multinomial(res, num_samples=1, generator=generator)
                    else:
                        correction_tok = torch.multinomial(p_j, num_samples=1, generator=generator)
                    break

        if rejected_at is not None:
            assert correction_tok is not None
            k_acc = rejected_at
            emitted_list = draft_ids[:k_acc] + [correction_tok]
            accepted_seq = torch.cat(emitted_list, dim=1)
            next_anchor = correction_tok
            # Valid cached inputs are `anchor_id` (pos T) and `d_0..d_{k_acc-1}` (pos T+1..T+k_acc) -> length T+k_acc+1
            new_T = base_len_T + k_acc + 1
            if new_T < base_len_T + m:
                DualLoopCacheManager.crop_layer_range(main_cache, range(n_total), new_T, base_len_T + m, snap_main)
                DualLoopCacheManager.crop_layer_range(
                    p2_cache, range(l_start, l_end + 1), new_T, base_len_T + m, snap_p2
                )
        else:
            k_acc = m
            accepted_seq = torch.cat(draft_ids, dim=1)
            next_anchor = draft_ids[-1]
            new_T = base_len_T + m

        assert DualLoopCacheManager.assert_sync_invariant(main_cache, l_start, l_end) == new_T
        return accepted_seq, next_anchor, {
            "drafted": m,
            "accepted_drafts": k_acc,
            "emitted": int(accepted_seq.shape[1]),
            "cache_len": new_T,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 16,
        gamma: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        """Full lossless autoregressive generation using Route A 18-layer verification."""
        from transformers.cache_utils import DynamicCache

        if input_ids.shape[0] != 1:
            raise ValueError("SelfSpeculativeLoopDecoder.generate currently supports batch_size=1")
        main_cache = DynamicCache(config=self.lm.config)
        out = self.model(input_ids=input_ids, past_key_values=main_cache, use_cache=True)
        first_logits = out.logits[:, -1, :].float()
        if temperature <= 0.0:
            first_tok = first_logits.argmax(dim=-1, keepdim=True)
        else:
            p0 = logits_to_filtered_probs(first_logits, temperature=temperature, top_p=top_p)
            first_tok = torch.multinomial(p0, num_samples=1, generator=generator)

        generated = [first_tok]
        emitted_total = 1
        anchor = first_tok
        rounds = 0
        total_drafted = 0
        total_accepted = 0

        if eos_token_id is not None and int(first_tok[0, 0].item()) == int(eos_token_id):
            return torch.cat([input_ids, first_tok], dim=1), main_cache, {
                "rounds": 0,
                "emitted": 1,
                "accept_rate": 1.0,
            }

        while emitted_total < int(max_new_tokens):
            rem = int(max_new_tokens) - emitted_total
            step_gamma = min(int(gamma if gamma is not None else self.gamma), rem)
            acc_seq, anchor, stats = self.step_speculative(
                anchor,
                main_cache,
                gamma=step_gamma,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_token_id,
                generator=generator,
            )
            rounds += 1
            total_drafted += int(stats["drafted"])
            total_accepted += int(stats["accepted_drafts"])

            if acc_seq.shape[1] > rem:
                acc_seq = acc_seq[:, :rem]
            generated.append(acc_seq)
            emitted_total += int(acc_seq.shape[1])

            if eos_token_id is not None and bool((acc_seq == int(eos_token_id)).any().item()):
                # Truncate cleanly after first EOS
                full_gen = torch.cat(generated, dim=1)
                eos_pos = int(torch.nonzero(full_gen[0] == int(eos_token_id), as_tuple=False)[0, 0].item())
                full_gen = full_gen[:, : eos_pos + 1]
                return torch.cat([input_ids, full_gen], dim=1), main_cache, {
                    "rounds": rounds,
                    "emitted": int(full_gen.shape[1]),
                    "accept_rate": total_accepted / max(1, total_drafted),
                }

        full_gen = torch.cat(generated, dim=1)[:, : int(max_new_tokens)]
        return torch.cat([input_ids, full_gen], dim=1), main_cache, {
            "rounds": rounds,
            "emitted": int(full_gen.shape[1]),
            "accept_rate": total_accepted / max(1, total_drafted),
        }


# ---------------------------------------------------------------------------
# 7. AdaptiveMiddleLoopSkipper (Route B MoRD Token-Selective Pass-2 Bypass)
# ---------------------------------------------------------------------------


class _ScatterWriteCacheView:
    """In-place scatter cache view for compacted `MoRD` active-token Pass-2 attention (zero double-append).

    `pass2_cache` already holds full zero-hole length `T + S` (initialized via `B-KV1`).
    When `lm.layers[li]` executes on the compacted `M_act` active tokens and calls
    `cache.update(k_active, v_active, li)`, this view overwrites the exact active slots
    inside `pass2_cache.layers[li]` in-place and returns the full zero-hole `(K, V)`.
    """

    def __init__(
        self,
        pass2_cache: Any,
        active_indices: torch.Tensor,
        *,
        chunk_len: int,
    ) -> None:
        self._p2 = pass2_cache
        self._active_idx = active_indices  # 1D LongTensor [M_act] in [0, chunk_len)
        self._chunk_len = int(chunk_len)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lyr = self._p2.layers[layer_idx]
        dst_k = lyr.keys
        dst_v = lyr.values
        phys_len = int(dst_k.shape[-2])
        tail_start = max(0, phys_len - self._chunk_len)
        visible_offset = max(0, self._chunk_len - phys_len)

        keep = self._active_idx >= visible_offset
        if bool(keep.any().item()):
            vis_act = self._active_idx[keep]
            dst_pos = (vis_act - visible_offset + tail_start).to(device=dst_k.device)
            src_sel = torch.nonzero(keep, as_tuple=False).squeeze(-1).to(device=key_states.device)
            # Clone to stay autograd-safe if ever called under grad, else in-place write
            if dst_k.requires_grad or key_states.requires_grad:
                dst_k = dst_k.clone()
                dst_v = dst_v.clone()
                dst_k[:, :, dst_pos, :] = key_states[:, :, src_sel, :].to(device=dst_k.device, dtype=dst_k.dtype)
                dst_v[:, :, dst_pos, :] = value_states[:, :, src_sel, :].to(device=dst_v.device, dtype=dst_v.dtype)
                lyr.keys = dst_k
                lyr.values = dst_v
            else:
                dst_k[:, :, dst_pos, :] = key_states[:, :, src_sel, :].to(device=dst_k.device, dtype=dst_k.dtype)
                dst_v[:, :, dst_pos, :] = value_states[:, :, src_sel, :].to(device=dst_v.device, dtype=dst_v.dtype)
        return lyr.keys, lyr.values

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self._p2.get_seq_length(layer_idx))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._p2, name)


def _build_compacted_causal_mask(
    q_pos: torch.Tensor,
    total_kv_len: int,
    phys_kv_len: int,
    *,
    sliding_window: int | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build explicit `[B, 1, M_act, phys_kv_len]` additive causal (+ optional sliding) mask."""
    dev = q_pos.device
    k_start = int(total_kv_len) - int(phys_kv_len)
    k_pos = torch.arange(k_start, int(total_kv_len), device=dev, dtype=torch.long)  # [phys_kv_len]
    # q_pos: [B, M_act]
    diff = q_pos.unsqueeze(-1) - k_pos.view(1, 1, -1)  # [B, M_act, phys_kv_len]
    allowed = diff >= 0
    if sliding_window is not None and int(sliding_window) > 0:
        allowed = allowed & (diff < int(sliding_window))
    # Prevent all-False rows (NaN softmax) if a single-shot prefill exceeds sliding_window - 1
    empty_rows = ~allowed.any(dim=-1, keepdim=True)
    if bool(empty_rows.any().item()) and int(phys_kv_len) > 0:
        fallback = torch.zeros_like(allowed)
        fallback[..., 0] = True
        allowed = torch.where(empty_rows, fallback, allowed)
    min_val = torch.finfo(dtype).min
    mask = torch.zeros(allowed.shape, device=dev, dtype=dtype)
    mask = mask.masked_fill(~allowed, min_val)
    return mask.unsqueeze(1)


class AdaptiveMiddleLoopSkipper:
    """Route B `MoRD` (Mixture-of-Recurrent-Depths) token-selective Pass-2 bypass for Prefill & Verify.

    Attaches directly to `ctrl.spec_loop_hook`. Guarantees zero KV holes via `Pass1ToPass2KVForwarder`:
    - Skipped tokens bypass `L{loop_start}..L{loop_end}` Pass-2 completely (0 Attention/MoE FLOPs),
      using `LatentDeltaSpeculator` hidden refinement + `B-KV1` RoPE-commutative KV forwarding.
    - Active high-curvature tokens are stream-compacted, run real Pass-2, and scatter exact KVs
      back into `pass2_cache` in-place (zero double-append).
    """

    def __init__(
        self,
        speculator: LatentDeltaSpeculator,
        kv_forwarder: Pass1ToPass2KVForwarder,
        *,
        risk_threshold: float = 0.50,
        gamma_flux: float = 0.50,
        target_active_ratio: float | None = None,
    ) -> None:
        self.speculator = speculator
        self.kv_forwarder = kv_forwarder
        self.risk_threshold = float(risk_threshold)
        self.gamma_flux = float(gamma_flux)
        self.target_active_ratio = target_active_ratio

        self.total_tokens: int = 0
        self.active_tokens: int = 0
        self.skipped_tokens: int = 0

    @property
    def skip_rate(self) -> float:
        return self.skipped_tokens / max(1, self.total_tokens)

    def reset_stats(self) -> None:
        self.total_tokens = 0
        self.active_tokens = 0
        self.skipped_tokens = 0

    def select_active_mask(
        self,
        h_entry: torch.Tensor,
        h_pass1: torch.Tensor,
        ctrl: TweakedGemma4MiddleLoopController,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(active_mask [B, S], h_spec_out, h_spec_p2, curvature_score)`."""
        delta_pred, s_prob = self.speculator(h_entry, h_pass1, pass_idx=2)
        h_spec_p2 = (h_pass1.float() + delta_pred.float()).to(dtype=h_pass1.dtype)
        h_spec_out = ctrl.adapter.merge_pass2_output(h_pass1, h_spec_p2)
        chi = LatentDeltaSpeculator.compute_curvature_score(
            h_pass1, h_spec_out, s_prob, gamma_flux=self.gamma_flux
        )
        bsz, seq_len = chi.shape[0], chi.shape[1]

        if self.target_active_ratio is not None and seq_len > 1:
            ratio = max(0.0, min(1.0, float(self.target_active_ratio)))
            k_keep = int(round(seq_len * ratio))
            active_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=chi.device)
            if k_keep >= seq_len:
                active_mask.fill_(True)
            elif k_keep > 0:
                topk_idx = torch.topk(chi, k=k_keep, dim=-1).indices
                active_mask.scatter_(1, topk_idx, True)
        else:
            active_mask = chi >= self.risk_threshold
        return active_mask, h_spec_out, h_spec_p2, chi

    def run_pass2(
        self,
        *,
        lm: Any,
        ctrl: TweakedGemma4MiddleLoopController,
        h_entry: torch.Tensor,
        h_pass1: torch.Tensor,
        per_layer_inputs: torch.Tensor | None,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        causal_mask_mapping: dict[str, Any],
        position_ids: torch.Tensor,
        main_cache: Any,
        pass2_cache: Any,
        layer_kwargs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute `MoRD` token-selective Pass 2 while strictly preserving `pass2_cache` zero-hole alignment."""
        from transformers.models.gemma4 import modeling_gemma4 as mg

        l_start = int(ctrl.loop_start)
        l_end = int(ctrl.loop_end)
        bsz, seq_len, _ = h_pass1.shape

        active_mask, h_spec_out, h_spec_p2, _chi = self.select_active_mask(h_entry, h_pass1, ctrl)
        n_total_toks = bsz * seq_len
        n_active_toks = int(active_mask.sum().item())
        self.total_tokens += n_total_toks
        self.active_tokens += n_active_toks
        self.skipped_tokens += n_total_toks - n_active_toks

        # Case 1: 100% skipped -> 0 Pass-2 Attention/MoE FLOPs + zero-hole B-KV1 forward
        if n_active_toks == 0:
            if main_cache is not None and pass2_cache is not None:
                self.kv_forwarder.forward_on_skipped_step(main_cache, pass2_cache, q_len=seq_len)
            return h_spec_out, h_spec_p2

        # Case 2: 100% active -> standard full Pass-2 execution
        if n_active_toks == n_total_toks:
            h_p2 = ctrl.adapter.prepare_pass2_entry(h_entry, h_pass1)
            shared_kv_p2 = mg.KVSharingDict()
            with ctrl.pass2_router_context():
                for i in range(l_start, l_end + 1):
                    pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
                    lt = lm.config.layer_types[i]
                    h_p2 = lm.layers[i](
                        h_p2,
                        pli,
                        shared_kv_states=shared_kv_p2,
                        position_embeddings=position_embeddings[lt],
                        attention_mask=causal_mask_mapping[lt],
                        position_ids=position_ids,
                        cache=pass2_cache,
                        **layer_kwargs,
                    )
            return ctrl.adapter.merge_pass2_output(h_pass1, h_p2), h_p2

        # Case 3: Mixed MoRD Prefill / Verify (`0 < active < B*S`)
        # Unify active sequence positions across batch (`B=1` is exact; `B>1` keeps rectangular shape)
        active_union = active_mask.any(dim=0)  # [S]
        active_idx = torch.nonzero(active_union, as_tuple=False).squeeze(-1)  # [M_act]

        if main_cache is not None and pass2_cache is not None:
            # First pre-fill ALL S slots into `pass2_cache` via zero-FLOP RoPE-commutative B-KV1
            self.kv_forwarder.forward_on_skipped_step(main_cache, pass2_cache, q_len=seq_len)
            scatter_view = _ScatterWriteCacheView(pass2_cache, active_idx, chunk_len=seq_len)

            h_p2_in_full = ctrl.adapter.prepare_pass2_entry(h_entry, h_pass1)
            h_act = h_p2_in_full.index_select(1, active_idx)
            pos_ids_act = position_ids.index_select(1, active_idx) if position_ids.shape[1] == seq_len else position_ids
            pos_emb_act = {
                lt: (cos.index_select(1, active_idx), sin.index_select(1, active_idx))
                for lt, (cos, sin) in position_embeddings.items()
            }
            sw = int(getattr(lm.config, "sliding_window", 1024) or 1024)
            shared_kv_p2 = mg.KVSharingDict()

            with ctrl.pass2_router_context():
                for i in range(l_start, l_end + 1):
                    pli = (
                        per_layer_inputs[:, :, i, :].index_select(1, active_idx)
                        if per_layer_inputs is not None
                        else None
                    )
                    lt = lm.config.layer_types[i]
                    p2_lyr = pass2_cache.layers[i]
                    total_kv_len = int(pass2_cache.get_seq_length(i))
                    phys_kv_len = int(p2_lyr.keys.shape[-2])
                    act_mask = _build_compacted_causal_mask(
                        pos_ids_act,
                        total_kv_len=total_kv_len,
                        phys_kv_len=phys_kv_len,
                        sliding_window=sw if lt == "sliding_attention" else None,
                        dtype=h_act.dtype,
                    )
                    h_act = lm.layers[i](
                        h_act,
                        pli,
                        shared_kv_states=shared_kv_p2,
                        position_embeddings=pos_emb_act[lt],
                        attention_mask=act_mask,
                        position_ids=pos_ids_act,
                        cache=scatter_view,
                        **layer_kwargs,
                    )

            h_p2_merged = h_spec_p2.clone()
            h_p2_merged[:, active_idx, :] = h_act
            h_out_exact = ctrl.adapter.merge_pass2_output(h_pass1, h_p2_merged)
            # Keep exact speculative merge on skipped positions and exact Pass-2 merge on active positions
            mask_3d = active_mask.unsqueeze(-1)
            h_out = torch.where(mask_3d, h_out_exact, h_spec_out)
            h_p2_final = torch.where(mask_3d, h_p2_merged, h_spec_p2)
            return h_out, h_p2_final

        # Cache-less forward fallback: run Pass 2 on full sequence and blend by active_mask
        h_p2 = ctrl.adapter.prepare_pass2_entry(h_entry, h_pass1)
        shared_kv_p2 = mg.KVSharingDict()
        with ctrl.pass2_router_context():
            for i in range(l_start, l_end + 1):
                pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
                lt = lm.config.layer_types[i]
                h_p2 = lm.layers[i](
                    h_p2,
                    pli,
                    shared_kv_states=shared_kv_p2,
                    position_embeddings=position_embeddings[lt],
                    attention_mask=causal_mask_mapping[lt],
                    position_ids=position_ids,
                    cache=None,
                    **layer_kwargs,
                )
        h_out_exact = ctrl.adapter.merge_pass2_output(h_pass1, h_p2)
        mask_3d = active_mask.unsqueeze(-1)
        return torch.where(mask_3d, h_out_exact, h_spec_out), torch.where(mask_3d, h_p2, h_spec_p2)
