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
        hel = retrofit_qkv_weights_into_helical_gqa(
            q_w, k_w, v_w, o_w, d_gate=16, clock_mode=mode, rope_layout="interleaved"
        )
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


def test_retrofit_half_split_hf_rope_matches_rotate_half_dot_products_on_top_62_planes() -> None:
    """Verify default `rope_layout='half_split'` maps HF `(j, j+64)` planes losslessly into interleaved `(2j, 2j+1)`."""
    torch.manual_seed(404)
    d_model = 512
    q_w = torch.randn(4 * 128, d_model) * 0.05
    k_w = torch.randn(2 * 128, d_model) * 0.05
    v_w = torch.randn(2 * 128, d_model) * 0.05
    o_w = torch.randn(d_model, 4 * 128) * 0.05

    hel = retrofit_qkv_weights_into_helical_gqa(q_w, k_w, v_w, o_w, d_gate=16, rope_layout="half_split")
    q_part, k_part, _, _ = hel.qkvu.weight.split([4 * 124, 2 * 124, 2 * 128, hel.u_dim], dim=0)

    x_m = torch.randn(d_model)
    x_n = torch.randn(d_model)
    inv_freq = hel.inv_freq[:62]
    phi_m = 7.0 * inv_freq
    phi_n = 3.0 * inv_freq

    # HF half-split RoPE dot product on planes 0..61 (head 0 <-> kv head 0)
    q_hf = (q_w[:128] @ x_m)
    k_hf = (k_w[:128] @ x_n)
    q_hf_rot_e = q_hf[:62] * torch.cos(phi_m) - q_hf[64:126] * torch.sin(phi_m)
    q_hf_rot_o = q_hf[:62] * torch.sin(phi_m) + q_hf[64:126] * torch.cos(phi_m)
    k_hf_rot_e = k_hf[:62] * torch.cos(phi_n) - k_hf[64:126] * torch.sin(phi_n)
    k_hf_rot_o = k_hf[:62] * torch.sin(phi_n) + k_hf[64:126] * torch.cos(phi_n)
    dot_hf = (q_hf_rot_e * k_hf_rot_e + q_hf_rot_o * k_hf_rot_o).sum()

    # Retrofitted interleaved HelicalStateGatedGQA dot product on channels 0..123 (with Q_SCALE_124_TO_128)
    q_il = (q_part[:124] @ x_m).view(62, 2) * Q_SCALE_124_TO_128
    k_il = (k_part[:124] @ x_n).view(62, 2)
    q_il_rot0 = q_il[:, 0] * torch.cos(phi_m) - q_il[:, 1] * torch.sin(phi_m)
    q_il_rot1 = q_il[:, 0] * torch.sin(phi_m) + q_il[:, 1] * torch.cos(phi_m)
    k_il_rot0 = k_il[:, 0] * torch.cos(phi_n) - k_il[:, 1] * torch.sin(phi_n)
    k_il_rot1 = k_il[:, 0] * torch.sin(phi_n) + k_il[:, 1] * torch.cos(phi_n)
    dot_il = (q_il_rot0 * k_il_rot0 + q_il_rot1 * k_il_rot1).sum()

    assert abs(float((dot_hf - dot_il).detach())) < 1e-5

