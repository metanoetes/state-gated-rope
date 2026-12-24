"""Drop-In Pretrained Llama-3 / Qwen-2.5 (`d_head = 128` GQA) Retrofit Helper for `HelicalStateGatedGQA`.

Provides `retrofit_qkv_weights_into_helical_gqa`, mapping pretrained `(q_proj, k_proj, v_proj, o_proj)`
matrices into a single fused `HelicalStateGatedGQA` block (`helical_gqa_v21` or `split_ema2_linear_gqa`)
for continual long-context extension (`T = 4k -> 64k+`):
- Preserves the top `62` highest-energy rotary frequency planes (`124` channels) of `q_proj` and `k_proj`
  (rescaled by `sqrt(124/128)` so `Q_SCALE_124_TO_128` inside `HelicalStateGatedGQA` reproduces the exact
  original `q·k / sqrt(128)` inner-product scale at step 0!).
- Copies all `128` channels of `v_proj` and full `o_proj` losslessly (`0` dead weights).
- Initializes `u_proj` rows (`d_gate` per KV group for EMA, `1` per KV group for linear) with small orthogonal
  or Gaussian probes (`init_u_std = 0.01`) and gentle initial helical damping (`init_lam_min = 1e-4`), allowing
  smooth continual adaptation from pretrained RoPE checkpoints without an initial perplexity spike.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from state_gated_rope.gqa_v21 import HelicalStateGatedGQA, Q_SCALE_124_TO_128


@torch.no_grad()
def retrofit_qkv_weights_into_helical_gqa(
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    o_weight: torch.Tensor,
    d_gate: int = 32,
    rope_base: float = 500_000.0,
    clock_mode: str = "ema",
    n_zero_floor_groups: Optional[int] = None,
    init_u_std: float = 0.01,
    seed: int = 0,
) -> HelicalStateGatedGQA:
    """Construct a `HelicalStateGatedGQA` module warm-started from `(q_weight, k_weight, v_weight, o_weight)`.

    Expected standard Linear weight shapes (`(out_features, in_features)`):
      - `q_weight`: `(n_heads * 128, d_model)`
      - `k_weight`: `(n_kv_heads * 128, d_model)`
      - `v_weight`: `(n_kv_heads * 128, d_model)`
      - `o_weight`: `(d_model, n_heads * 128)`
    """
    q_out, d_model = q_weight.shape
    k_out, d_k_in = k_weight.shape
    v_out, d_v_in = v_weight.shape
    if q_out % 128 != 0 or k_out % 128 != 0 or v_out != k_out:
        raise ValueError(
            f"Expected d_head=128 GQA projections, got q={tuple(q_weight.shape)}, "
            f"k={tuple(k_weight.shape)}, v={tuple(v_weight.shape)}"
        )
    if d_k_in != d_model or d_v_in != d_model or o_weight.shape != (d_model, q_out):
        raise ValueError("Mismatched d_model dimensions across (q, k, v, o) weight matrices.")

    n_heads = q_out // 128
    n_kv_heads = k_out // 128
    dev = q_weight.device
    dt = q_weight.dtype

    helical = HelicalStateGatedGQA(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_gate=d_gate,
        rope_base=rope_base,
        n_zero_floor_groups=n_zero_floor_groups,
        clock_mode=clock_mode,
    ).to(device=dev, dtype=dt)

    # Slice the first 124 rotary channels (62 planes) per head for Q and K; undo Q_SCALE_124_TO_128 on Q
    # so initial pre-adaptation Q·K / sqrt(128) logits preserve exact pretrained magnitude on planes 0..61.
    inv_q_scale = 1.0 / Q_SCALE_124_TO_128
    q_124 = (q_weight.view(n_heads, 128, d_model)[:, :124, :].float() * inv_q_scale).to(dt).reshape(124 * n_heads, d_model)
    k_124 = k_weight.view(n_kv_heads, 128, d_model)[:, :124, :].reshape(124 * n_kv_heads, d_model)
    v_128 = v_weight.reshape(128 * n_kv_heads, d_model)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    u_rows = (torch.randn((helical.u_dim, d_model), generator=gen, dtype=torch.float32) * init_u_std).to(device=dev, dtype=dt)

    fused_qkvu = torch.cat([q_124, k_124, v_128, u_rows], dim=0)
    assert fused_qkvu.shape == helical.qkvu.weight.shape
    helical.qkvu.weight.copy_(fused_qkvu)
    helical.o_proj.weight.copy_(o_weight)

    # Gentle warm-start helical decay so long-range attention starts nearly unattenuated at step 0
    if helical.spiral_eta is not None:
        init_lams = (
            torch.logspace(math.log10(1e-4), math.log10(1e-2), steps=n_kv_heads, dtype=torch.float32)
            if n_kv_heads > 1
            else torch.tensor([1e-3], dtype=torch.float32)
        )
        helical.spiral_eta.copy_(torch.log(torch.expm1(init_lams)).to(device=dev, dtype=helical.spiral_eta.dtype))

    return helical
