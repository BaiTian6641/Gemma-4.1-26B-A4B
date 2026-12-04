"""Qwen4-35B-A3B-Loop64 Edge-Friendly Engine (`Q27.2`):
  - Strictly capped 64L Sandwich Loop (`Prelude L0..L11 + Core L12..L35 x 2 + Coda L36..L39`)
  - Conditional Math/Physics Targeted Latent Micro-Loop (`SpecLoop-MP` over empirically probed QSA super-block)
  - Orthogonal Two-Layer Acceleration: `SpecLoop` (Depth-Axis MoRD + B-KV1 + 28L Suffix Verify) x `DSpark` (Token-Axis Parallel Block + Rank-256 Markov + FR-Spec 32K)
  - Surgical Split-Memory NVFP4-QAT + APOLLO (`Engram` + `L0..L11` + `192/256` generalist experts frozen).
"""
from .qwen4_loop64 import (
    Qwen4DSparkDrafter,
    Qwen4LatentDeltaSpeculator,
    Qwen4Loop64Config,
    Qwen4MiddleLoop64Controller,
    Qwen4PassRouterAdapter,
    Qwen4SinkhornMHCMixer,
    sinkhorn_knopp_birkhoff,
)

__all__ = [
    "Qwen4DSparkDrafter",
    "Qwen4LatentDeltaSpeculator",
    "Qwen4Loop64Config",
    "Qwen4MiddleLoop64Controller",
    "Qwen4PassRouterAdapter",
    "Qwen4SinkhornMHCMixer",
    "sinkhorn_knopp_birkhoff",
]
