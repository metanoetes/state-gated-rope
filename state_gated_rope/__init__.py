"""State-Gated RoPE benchmark package."""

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
    "CausalAttentionArm",
    "EMANoveltyGate",
    "ToyCausalTransformer",
    "apply_rotary",
    "parallel_ema_scan",
    "sequential_ema_reference",
    "CONTENT_VOCAB",
    "TOTAL_VOCAB",
    "generate_mqar_batch",
    "generate_kv_overwrite_batch",
    "generate_semantic_offset_batch",
]
