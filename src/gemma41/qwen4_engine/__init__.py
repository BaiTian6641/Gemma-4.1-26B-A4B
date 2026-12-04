"""Qwen4-35B-A3B-NVFP4 Surgical Split-Memory QAT, 64L Loop + Dual-Anchor SpecLoop-MP, DSpark, and Gemini-4 Voice v3."""
from gemma41.qwen4_engine.qwen4_loader import (
    LoadedQwen4SurgicalBundle,
    PROTECT_EXACT_ADAMW_PATTERNS,
    Qwen4SurgicalFreezeConfig,
    build_packed_qwen4_masks,
    compute_packed_segment_spans,
    load_surgical_qwen4_nvfp4,
)
from gemma41.qwen4_engine.qwen4_loop64 import (
    Qwen4DSparkDrafter,
    Qwen4LatentDeltaSpeculator,
    Qwen4Loop64Config,
    Qwen4MiddleLoop64Controller,
    Qwen4PassRouterAdapter,
    Qwen4SinkhornMHCMixer,
    sinkhorn_knopp_birkhoff,
)
from gemma41.qwen4_engine.qwen4_quant import (
    CoatQwen4Controller,
    MmapShardedFP8NGramEmbedding,
    Qwen4MXFP8Linear,
    decode_e8m0_u8,
    dequant_mxfp8_weight,
    encode_e8m0_u8,
    mxfp8_fake_quant_ste,
    pack_mxfp8_weight,
)
from gemma41.qwen4_engine.qwen4_split_moe import (
    PackedNVFP4Expert,
    Qwen4SurgicalMoEBank,
    wrap_qwen4_router_with_pass_adapter,
)
from gemma41.qwen4_engine.qwen4_voice_v3 import (
    OrthogonalVoiceSubspaceProjector,
    Qwen4VoiceV3Config,
    audit_prose_for_slop_and_pacing,
    compute_qwen4_voice_v3_composite_loss,
    compute_slap_think_loop_penalty,
    detect_think_loop_onset_positions,
)

__all__ = [
    "CoatQwen4Controller",
    "LoadedQwen4SurgicalBundle",
    "MmapShardedFP8NGramEmbedding",
    "OrthogonalVoiceSubspaceProjector",
    "PROTECT_EXACT_ADAMW_PATTERNS",
    "PackedNVFP4Expert",
    "Qwen4DSparkDrafter",
    "Qwen4LatentDeltaSpeculator",
    "Qwen4Loop64Config",
    "Qwen4MXFP8Linear",
    "Qwen4MiddleLoop64Controller",
    "Qwen4PassRouterAdapter",
    "Qwen4SinkhornMHCMixer",
    "Qwen4SurgicalFreezeConfig",
    "Qwen4SurgicalMoEBank",
    "Qwen4VoiceV3Config",
    "audit_prose_for_slop_and_pacing",
    "build_packed_qwen4_masks",
    "compute_packed_segment_spans",
    "compute_qwen4_voice_v3_composite_loss",
    "compute_slap_think_loop_penalty",
    "decode_e8m0_u8",
    "dequant_mxfp8_weight",
    "detect_think_loop_onset_positions",
    "encode_e8m0_u8",
    "load_surgical_qwen4_nvfp4",
    "mxfp8_fake_quant_ste",
    "pack_mxfp8_weight",
    "sinkhorn_knopp_birkhoff",
    "wrap_qwen4_router_with_pass_adapter",
]
