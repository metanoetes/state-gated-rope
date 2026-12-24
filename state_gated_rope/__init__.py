"""State-Gated RoPE benchmark and 124M FlashAttention-3 / Triton scale package."""

from bpe_124m import (
    CausalBPETransformer,
    FastEMANoveltyGate,
    FastGramSubspaceGate,
    ScaleAttentionArm,
    ScaleLMConfig,
    chunked_ema_prev_scan,
    flash_spiral_sdpa_aligned,
    flash_spiral_sdpa_in_place_64_fused,
    fused_clock_rotary,
)

from .gqa_v21 import (
    GQAScaleConfig,
    GQAScaleTransformer,
    HelicalStateGatedGQA,
    StandardRoPEGQA,
    compute_gqa_matched_dff,
    compute_gqa_matched_layer_dffs,
)
from .layers import (
    CausalAttentionArm,
    EMANoveltyGate,
    GramSubspaceGate,
    apply_rotary,
    flash_spiral_sdpa,
    parallel_ema_scan,
    sequential_ema_reference,
)
from .models import ToyCausalTransformer
from .tasks import (
    CONTENT_VOCAB,
    TOTAL_VOCAB,
    generate_kv_overwrite_batch,
    generate_mqar_batch,
    generate_semantic_offset_batch,
)

__all__ = [
    "HelicalStateGatedGQA",
    "StandardRoPEGQA",
    "GQAScaleConfig",
    "GQAScaleTransformer",
    "compute_gqa_matched_dff",
    "compute_gqa_matched_layer_dffs",
    "ScaleLMConfig",
    "CausalBPETransformer",
    "ScaleAttentionArm",
    "FastEMANoveltyGate",
    "FastGramSubspaceGate",
    "chunked_ema_prev_scan",
    "fused_clock_rotary",
    "flash_spiral_sdpa_in_place_64_fused",
    "flash_spiral_sdpa_aligned",
    "CausalAttentionArm",
    "EMANoveltyGate",
    "GramSubspaceGate",
    "ToyCausalTransformer",
    "apply_rotary",
    "flash_spiral_sdpa",
    "parallel_ema_scan",
    "sequential_ema_reference",
    "CONTENT_VOCAB",
    "TOTAL_VOCAB",
    "generate_mqar_batch",
    "generate_kv_overwrite_batch",
    "generate_semantic_offset_batch",
]
