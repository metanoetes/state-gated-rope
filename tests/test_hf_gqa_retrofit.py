"""Unit tests for `examples/hf_gqa_retrofit.py` (pretrained Llama-3 / Qwen-2.5 GQA weight conversion)."""

from __future__ import annotations

import torch

from examples.hf_gqa_retrofit import retrofit_qkv_weights_into_helical_gqa
from state_gated_rope.gqa_v21 import Q_SCALE_124_TO_128, StandardRoPEGQA


def test_retrofit_qkv_weights_preserves_pretrained_slices_and_runs_kv_decode() -> None:
    torch.manual_seed(303)
    std = StandardRoPEGQA(d_model=512, n_heads=4, n_kv_heads=2, rope_base=500_000.0)
    q_w, k_w, v_w = std.qkv.weight.split([4 * 128, 2 * 128, 2 * 128], dim=0)
    o_w = std.o_proj.weight

    for mode in ("ema", "linear"):
        hel = retrofit_qkv_weights_into_helical_gqa(q_w, k_w, v_w, o_w, d_gate=16, clock_mode=mode)
        # Verify exact lossless V and O weight preservation + inverse-scaled Q[:124]
        q_part, k_part, v_part, _ = hel.qkvu.weight.split([4 * 124, 2 * 124, 2 * 128, hel.u_dim], dim=0)
        assert torch.allclose(v_part, v_w)
        assert torch.allclose(hel.o_proj.weight, o_w)
        assert torch.allclose(k_part.view(2, 124, 512), k_w.view(2, 128, 512)[:, :124, :])
        assert torch.allclose(q_part.view(4, 124, 512) * Q_SCALE_124_TO_128, q_w.view(4, 128, 512)[:, :124, :], atol=1e-6)

        x = torch.randn(2, 16, 512)
        y_full, _ = hel(x)
        k_c = torch.zeros(2, 2, 16, 128)
        v_c = torch.zeros(2, 2, 16, 128)
        ema_s = torch.zeros(2, 2, 16) if mode == "ema" else None
        clk_s = torch.zeros(2, 2)
        y_p = hel.forward_with_kv_cache(x[:, :8, :], k_c, v_c, 0, ema_s, clk_s)
        outs = [y_p] + [hel.forward_with_kv_cache(x[:, t : t + 1, :], k_c, v_c, t, ema_s, clk_s) for t in range(8, 16)]
        assert (y_full - torch.cat(outs, dim=1)).abs().max().item() < 2e-5
