"""Unit tests for `examples/hf_gqa_retrofit.py` (pretrained Llama-3 / Qwen-2.5 GQA weight conversion)."""

from __future__ import annotations

import pytest
import torch

from examples.hf_gqa_retrofit import calibrate_sigma_logit_planes, retrofit_qkv_weights_into_helical_gqa
from state_gated_rope.gqa_v21 import HelicalStateGatedGQA, Q_SCALE_124_TO_128, StandardRoPEGQA, _gqa_qkvu_124_4_fwd_op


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


def test_sigma_logit_calibration_evicts_silent_and_constant_shift_planes_and_preserves_dot_products() -> None:
    """Verify `calibrate_sigma_logit_planes` selects silent/constant-bias planes and updates `inv_freq` losslessly."""
    torch.manual_seed(505)
    B, Hq, Hk, T = 2, 4, 2, 16
    q_rot = torch.randn(B, Hq, T, 128) * 0.5
    k_rot = torch.randn(B, Hk, T, 128) * 0.5

    # Make planes 3 and 17 silent (zero variance) on KV group 0, and planes 5 and 21 constant across keys on KV group 1
    q_rot[:, :2, :, 3] = 0.0
    q_rot[:, :2, :, 64 + 3] = 0.0
    k_rot[:, 0, :, 17] = 0.0
    k_rot[:, 0, :, 64 + 17] = 0.0

    # Constant key across all n => zero across-key variance (softmax-shift invariant!) even with large norm!
    k_rot[:, 1, :, 5] = 10.0
    k_rot[:, 1, :, 64 + 5] = -10.0
    k_rot[:, 1, :, 21] = 8.0
    k_rot[:, 1, :, 64 + 21] = 8.0

    evict_kv, sigma_kv = calibrate_sigma_logit_planes(q_rot, k_rot, n_evict=2, rope_layout="half_split", per_kv_group=True)
    assert evict_kv.shape == (2, 2) and sigma_kv.shape == (2, 64)
    assert evict_kv[0].tolist() == [3, 17]
    assert evict_kv[1].tolist() == [5, 21]

    # Uniform calibration across all groups
    q_u = torch.randn(B, Hq, T, 128) * 0.5
    k_u = torch.randn(B, Hk, T, 128) * 0.5
    for p_dead in (2, 19):
        k_u[:, :, :, p_dead] = 0.0
        k_u[:, :, :, 64 + p_dead] = 0.0
    evict_u, _ = calibrate_sigma_logit_planes(q_u, k_u, n_evict=2, rope_layout="half_split", per_kv_group=False)
    assert evict_u.tolist() == [2, 19]

    # Retrofit with uniform evict_planes=[2, 19] must match exact surviving 62-plane HF dot product using hel.inv_freq[:62]!
    d_model = 512
    q_w = torch.randn(Hq * 128, d_model) * 0.05
    k_w = torch.randn(Hk * 128, d_model) * 0.05
    v_w = torch.randn(Hk * 128, d_model) * 0.05
    o_w = torch.randn(d_model, Hq * 128) * 0.05
    hel = retrofit_qkv_weights_into_helical_gqa(
        q_w, k_w, v_w, o_w, d_gate=16, rope_layout="half_split", evict_planes=evict_u
    )
    assert hel.kept_planes.shape == (2, 62)
    kept_list = hel.kept_planes[0].tolist()
    assert 2 not in kept_list and 19 not in kept_list and len(kept_list) == 62

    x_m, x_n = torch.randn(d_model), torch.randn(d_model)
    full_freq = 1.0 / (500_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
    phi_m_ref = 7.0 * full_freq[kept_list]
    phi_n_ref = 3.0 * full_freq[kept_list]
    q_hf = q_w[:128] @ x_m
    k_hf = k_w[:128] @ x_n
    qe_hf = q_hf[kept_list] * torch.cos(phi_m_ref) - q_hf[[j + 64 for j in kept_list]] * torch.sin(phi_m_ref)
    qo_hf = q_hf[kept_list] * torch.sin(phi_m_ref) + q_hf[[j + 64 for j in kept_list]] * torch.cos(phi_m_ref)
    ke_hf = k_hf[kept_list] * torch.cos(phi_n_ref) - k_hf[[j + 64 for j in kept_list]] * torch.sin(phi_n_ref)
    ko_hf = k_hf[kept_list] * torch.sin(phi_n_ref) + k_hf[[j + 64 for j in kept_list]] * torch.cos(phi_n_ref)
    dot_hf = (qe_hf * ke_hf + qo_hf * ko_hf).sum()

    q_part, k_part, _, _ = hel.qkvu.weight.split([Hq * 124, Hk * 124, Hk * 128, hel.u_dim], dim=0)
    phi_m_h = 7.0 * hel.inv_freq[:62]
    phi_n_h = 3.0 * hel.inv_freq[:62]
    q_il = (q_part[:124] @ x_m).view(62, 2) * Q_SCALE_124_TO_128
    k_il = (k_part[:124] @ x_n).view(62, 2)
    qe_il = q_il[:, 0] * torch.cos(phi_m_h) - q_il[:, 1] * torch.sin(phi_m_h)
    qo_il = q_il[:, 0] * torch.sin(phi_m_h) + q_il[:, 1] * torch.cos(phi_m_h)
    ke_il = k_il[:, 0] * torch.cos(phi_n_h) - k_il[:, 1] * torch.sin(phi_n_h)
    ko_il = k_il[:, 0] * torch.sin(phi_n_h) + k_il[:, 1] * torch.cos(phi_n_h)
    dot_il = (qe_il * ke_il + qo_il * ko_il).sum()
    assert abs(float((dot_hf - dot_il).detach())) < 1e-5


def test_heterogeneous_per_kv_group_sigma_logit_carving_exact_rotary_dot_products_decode_bf16_and_state_dict() -> None:
    """Option B end-to-end verification: heterogeneous per-KV-group `evict_planes` `(H_kv, 2)` preserves exact
    surviving frequencies per KV group (`inv_freq` shape `(H_kv, 64)`), matches rotated Q·K dot products inside
    `_gqa_qkvu_124_4_fwd_op` on every KV group, passes backward & KV-cache decode, stays `fp32` under `.bfloat16()`,
    and persists across `state_dict()` save/reload.
    """
    torch.manual_seed(606)
    Hq, Hk, d_model = 4, 2, 512
    q_w = torch.randn(Hq * 128, d_model) * 0.05
    k_w = torch.randn(Hk * 128, d_model) * 0.05
    v_w = torch.randn(Hk * 128, d_model) * 0.05
    o_w = torch.randn(d_model, Hq * 128) * 0.05

    # Group 0 evicts fast planes [0, 1]; Group 1 evicts slow planes [62, 63]
    evict_het = torch.tensor([[0, 1], [62, 63]], dtype=torch.long)
    hel = retrofit_qkv_weights_into_helical_gqa(
        q_w, k_w, v_w, o_w, d_gate=16, rope_layout="half_split",
        evict_planes=evict_het, enable_jacobian=True, jacobian_ruler_zero=False,
    )
    assert hel.inv_freq.shape == (Hk, 64)
    assert hel.inv_freq.dtype == torch.float32
    assert hel.jacobian_ruler_zero is False
    assert torch.allclose(hel.get_jacobian_betas(), torch.tensor([1.0, 1.0]))

    full_freq = 1.0 / (500_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
    # Verify exact rotated Q·K dot products inside actual _gqa_qkvu_124_4_fwd_op for BOTH KV groups!
    x = torch.randn(1, 5, d_model)
    clock_test = torch.tensor([[[1.0, 2.5, 4.0, 7.0, 9.5], [0.5, 1.5, 3.0, 5.5, 8.0]]], dtype=torch.float32)
    qkvu = hel.qkvu(x)
    qkv_part, _ = qkvu.split([hel.qkv_dim, hel.u_dim], dim=-1)
    q_128, k_128, _ = _gqa_qkvu_124_4_fwd_op(
        qkv_part, clock_test, torch.zeros(Hk), hel.inv_freq.float(), Hq, Hk, False, True
    )
    m_i, n_i = 4, 1
    for hk in range(Hk):
        kept_list = hel.kept_planes[hk].tolist()
        assert torch.allclose(hel.inv_freq[hk, :62], full_freq[kept_list])
        hq = hk * (Hq // Hk)
        # Ground-truth HF half-split rotated Q·K / sqrt(128) on this group's surviving 62 planes
        phi_m = clock_test[0, hk, m_i] * full_freq[kept_list]
        phi_n = clock_test[0, hk, n_i] * full_freq[kept_list]
        q_hf = q_w[hq * 128 : (hq + 1) * 128] @ x[0, m_i]
        k_hf = k_w[hk * 128 : (hk + 1) * 128] @ x[0, n_i]
        qe = q_hf[kept_list] * torch.cos(phi_m) - q_hf[[j + 64 for j in kept_list]] * torch.sin(phi_m)
        qo = q_hf[kept_list] * torch.sin(phi_m) + q_hf[[j + 64 for j in kept_list]] * torch.cos(phi_m)
        ke = k_hf[kept_list] * torch.cos(phi_n) - k_hf[[j + 64 for j in kept_list]] * torch.sin(phi_n)
        ko = k_hf[kept_list] * torch.sin(phi_n) + k_hf[[j + 64 for j in kept_list]] * torch.cos(phi_n)
        dot_ref = (qe * ke + qo * ko).sum() / (128.0 ** 0.5)
        dot_got = (q_128[0, hq, m_i, :124] * k_128[0, hk, n_i, :124]).sum() / (128.0 ** 0.5)
        assert abs(float((dot_ref - dot_got).detach())) < 1e-5, f"Group {hk} rotary dot mismatch: {dot_ref} vs {dot_got}"

    # Verify full forward + backward + KV-cache decode parity on 2D inv_freq
    x_seq = (torch.randn(2, 12, d_model) * 0.2).requires_grad_(True)
    y_full, _ = hel(x_seq)
    y_full.pow(2).sum().backward()
    assert hel.qkvu.weight.grad is not None and torch.isfinite(hel.qkvu.weight.grad).all()

    with torch.no_grad():
        k_c = torch.zeros(2, Hk, 16, 128)
        v_c = torch.zeros(2, Hk, 16, 128)
        ema_s = torch.zeros(2, Hk, 16)
        clk_s = torch.zeros(2, Hk)
        y_p = hel.forward_with_kv_cache(x_seq.detach()[:, :6, :], k_c, v_c, 0, ema_s, clk_s)
        outs = [y_p] + [hel.forward_with_kv_cache(x_seq.detach()[:, t : t + 1, :], k_c, v_c, t, ema_s, clk_s) for t in range(6, 12)]
        assert (y_full.detach() - torch.cat(outs, dim=1)).abs().max().item() < 2e-5

    # Verify .bfloat16() preserves fp32 2D inv_freq AND state_dict() reloads cleanly into a fresh module (strict=True)
    sd = hel.state_dict()
    assert "inv_freq" in sd and sd["inv_freq"].shape == (Hk, 64)
    assert "kept_planes" not in sd
    hel_bf = hel.bfloat16()
    assert hel_bf.inv_freq.dtype == torch.float32
    assert torch.equal(hel_bf.inv_freq, sd["inv_freq"])
    hel_reload = HelicalStateGatedGQA(
        d_model=d_model, n_heads=Hq, n_kv_heads=Hk, d_gate=16, enable_jacobian=True, jacobian_ruler_zero=False
    )
    hel_reload.load_state_dict(sd, strict=True)
    assert hel_reload.inv_freq.dtype == torch.float32
    assert torch.equal(hel_reload.inv_freq, sd["inv_freq"])
    y_reload, _ = hel_reload(x_seq.detach())
    assert (y_reload - y_full.detach()).abs().max().item() < 1e-6

    # Verify meta-device load_state_dict(assign=True) preserves exact fp32 2D inv_freq
    with torch.device("meta"):
        hel_meta = HelicalStateGatedGQA(
            d_model=d_model, n_heads=Hq, n_kv_heads=Hk, d_gate=16, enable_jacobian=True, jacobian_ruler_zero=False
        )
    hel_meta.load_state_dict(sd, strict=True, assign=True)
    assert not hel_meta.inv_freq.is_meta and hel_meta.inv_freq.dtype == torch.float32
    assert torch.equal(hel_meta.inv_freq, sd["inv_freq"])

    # Verify failed load_state_dict (NaN / negative inv_freq) leaves existing persistent inv_freq uncorrupted
    orig_inv = hel_reload.inv_freq.detach().clone()
    for bad_inv in (
        torch.full((Hk, 64), float("nan")),
        torch.full((Hk, 64), -1.0),
    ):
        bad_sd = dict(sd)
        bad_sd["inv_freq"] = bad_inv
        for strict_flag in (True, False):
            with pytest.raises(RuntimeError, match="inv_freq"):
                hel_reload.load_state_dict(bad_sd, strict=strict_flag)
            assert torch.equal(hel_reload.inv_freq, orig_inv)

    # Verify float / bool evict_planes rejected explicitly (no silent truncation)
    for bad_ev in ([1.5, 2.5], [True, False]):
        with pytest.raises(ValueError, match="integer indices"):
            retrofit_qkv_weights_into_helical_gqa(q_w, k_w, v_w, o_w, evict_planes=bad_ev)  # type: ignore[arg-type]

    # Verify batch/seq shape guards in calibrate_sigma_logit_planes
    with pytest.raises(ValueError, match="Batch and sequence"):
        calibrate_sigma_logit_planes(torch.randn(2, 4, 8, 128), torch.randn(1, 2, 8, 128))
    with pytest.raises(ValueError, match="Batch and sequence"):
        calibrate_sigma_logit_planes(torch.randn(2, 4, 8, 128), torch.randn(2, 2, 6, 128))


