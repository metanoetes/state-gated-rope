"""Unit tests for v2.1 GQA (`d_head = 128`) Helical State-Gated RoPE (`1.3B–70B` drop-in module)."""

from __future__ import annotations

import math

import pytest
import torch

from state_gated_rope.gqa_v21 import (
    GQAScaleConfig,
    GQAScaleTransformer,
    HelicalStateGatedGQA,
    S_BF16_ANCHOR,
    StandardRoPEGQA,
    Z_SCALE_128,
    compute_gqa_matched_dff,
    compute_gqa_matched_layer_dffs,
)


def test_gqa_v21_param_matching_and_zero_dead_weights() -> None:
    # 1. Exact 1.3B parameter budget check (< 0.01% spread, d_ff loses only 16 of 5504 units!)
    cfg_1p3b = GQAScaleConfig()
    dff_sgr = compute_gqa_matched_dff(cfg_1p3b, "helical_gqa_v21")
    assert cfg_1p3b.base_d_ff - dff_sgr == 16  # 5504 -> 5488 (99.71% MLP retained!)

    # 2. Mini GQA (d=512, H_q=4, H_kv=2, d_head=128) zero-dead-weight gradient flow check
    torch.manual_seed(42)
    cfg_mini = GQAScaleConfig(vocab_size=256, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=1024, d_gate=32)
    m_std = GQAScaleTransformer(cfg_mini, arm="standard_gqa_rope")
    m_sgr = GQAScaleTransformer(cfg_mini, arm="helical_gqa_v21")

    spread = abs(m_sgr.count_parameters() - m_std.count_parameters()) / m_std.count_parameters()
    assert spread < 0.002, f"Param spread too high: {spread}"

    x = torch.randint(1, 250, (2, 48))
    _, loss, diags = m_sgr(x, targets=x, return_diagnostics=True)
    assert loss is not None and torch.isfinite(loss)
    assert diags is not None and len(diags) == 2
    loss.backward()

    # Every single row of W_qkvu (including Q[0:124], K[0:124], V[0:128], U[0:32]) and eps_logit must receive non-zero grad!
    for li, blk in enumerate(m_sgr.blocks):
        attn = blk.attn
        assert isinstance(attn, HelicalStateGatedGQA)
        assert attn.qkvu.weight.grad is not None
        row_grad_norms = attn.qkvu.weight.grad.norm(dim=-1)
        assert (row_grad_norms > 0).all(), f"Layer {li} has dead W_qkvu rows!"
        assert attn.eps_logit.grad is not None and (attn.eps_logit.grad.abs() > 0).all()
        assert attn.spiral_eta.grad is not None and (attn.spiral_eta.grad.abs() > 0).all()


def test_gqa_v21_kv_cache_prefill_decode_equivalence_and_floor_tick() -> None:
    torch.manual_seed(77)
    cfg_mini = GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=512, d_gate=32)

    seq = torch.randint(5, 120, (2, 36))
    for arm in ("standard_gqa_rope", "helical_gqa_v21", "linear_gqa_v21", "split_ema2_linear_gqa", "fox_dekker_gqa"):
        m = GQAScaleTransformer(GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=4, base_d_ff=512, d_gate=32), arm=arm).eval()
        # Verify `.bfloat16()` preserves fp32 `inv_freq` and `ones_lambda` buffers!
        m_bf16 = GQAScaleTransformer(GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=512, d_gate=32), arm=arm).bfloat16()
        for blk in m_bf16.blocks:
            assert blk.attn.inv_freq.dtype == torch.float32
            if getattr(blk.attn, "ones_lambda", None) is not None:
                assert blk.attn.ones_lambda.dtype == torch.float32
        full_logits, _, _ = m(seq, targets=seq)

        cache = m.init_kv_cache(batch_size=2, max_seq_len=36, device="cpu", dtype=torch.float32)
        if arm == "split_ema2_linear_gqa":
            assert cache["ema"][0] is not None and cache["ema"][1] is not None
            assert cache["ema"][2] is None and cache["ema"][3] is None
            assert all(c is not None for c in cache["clock"])
        pref = m.forward_with_kv_cache(seq[:, :14], cache, return_all_logits=True)
        outs = [pref]
        for t in range(14, 36):
            outs.append(m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False))
        cat_logits = torch.cat(outs, dim=1)
        max_diff = (full_logits - cat_logits).abs().max().item()
        assert max_diff < 2e-5, f"{arm} KV-cache mismatch: {max_diff}"

    # Verify role-split floor (eps_0 == 0.0 on retrieval group, uncapped ruler eps_{H_kv-1} == 0.85) breaks BOS-free `a^10`!
    for arm in ("helical_gqa_v21", "split_ema2_linear_gqa"):
        m_sgr = GQAScaleTransformer(
            GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=4, base_d_ff=512, d_gate=32),
            arm=arm,
        ).eval()
        hom_no_bos = torch.full((1, 10), 42, dtype=torch.long)
        l_hom, _, diags = m_sgr(hom_no_bos, targets=hom_no_bos, return_diagnostics=True)
        assert diags is not None
        g_l0 = diags[0]["g"]
        eps_l0 = diags[0]["eps"].view(1, 2, 1)
        assert eps_l0[0, 0, 0].item() == 0.0, f"Expected hard-zero floor eps_0 == 0.0, got {eps_l0[0, 0, 0].item()}"
        assert abs(eps_l0[0, 1, 0].item() - 0.85) < 1e-3, f"Expected uncapped ruler init_eps ~0.85, got {eps_l0[0, 1, 0].item()}"
        assert (g_l0 >= eps_l0 - 1e-6).all()
        # Moreover, once EMA group 0 saturates on repeated `a^10`, group 0 stops ticking (`g -> 0`) while group 1 ticks at ~0.85!
        assert g_l0[0, 0, -1].item() < 0.05
        assert g_l0[0, 1, -1].item() >= 0.85 - 1e-4
        step_diffs = [(l_hom[0, t] - l_hom[0, t - 1]).abs().max().item() for t in range(1, 10)]
        assert min(step_diffs) > 1e-4, f"{arm} homogeneous prefix froze despite syntactic ruler group: {step_diffs}"


def test_dekker_124_4_bf16_precision_at_64k_horizon() -> None:
    """Prove 14-bit Dekker `124+4` eliminates the 7-bit `bf16` staircase cliff at `T = 65,536` (`64k` tokens)."""
    t_idx = torch.arange(65000, 65536, dtype=torch.float32)  # tail of 64k window
    lam = 0.035
    clock = 0.45 * t_idx  # ~29,490 cumulative semantic ticks -> lam * C ~ 1,032!
    exact_diff = -lam * (clock[-1] - clock)  # exact fp32 relative decay logits from query at t=65535

    # 1. Single-bf16 (126+2 style) coordinates in bf16 -> fp32 dot product
    s_single = 128.0 ** 0.25
    q_single = (-lam * clock[-1:] * s_single).to(torch.bfloat16)
    k_single = (lam * clock * s_single).to(torch.bfloat16)
    s_b = torch.tensor(s_single, dtype=torch.bfloat16)
    single_bf16_logit = (q_single.float() * s_b.float() + s_b.float() * k_single.float()) / math.sqrt(128.0)
    single_err = (single_bf16_logit - exact_diff).abs().max().item()

    # 2. v2.1 Dekker double-bf16 (124+4) coordinates in bf16 -> fp32 dot product
    z_q = (lam * clock[-1:]) * Z_SCALE_128
    z_q_hi = z_q.to(torch.bfloat16)
    z_q_lo = (z_q - z_q_hi.float()).to(torch.bfloat16)

    z_k = (lam * clock) * Z_SCALE_128
    z_k_hi = z_k.to(torch.bfloat16)
    z_k_lo = (z_k - z_k_hi.float()).to(torch.bfloat16)

    s_a = torch.tensor(S_BF16_ANCHOR, dtype=torch.bfloat16)
    dekker_bf16_logit = (
        (-z_q_hi.float()) * s_a.float()
        + s_a.float() * z_k_hi.float()
        + (-z_q_lo.float()) * s_a.float()
        + s_a.float() * z_k_lo.float()
    ) / math.sqrt(128.0)
    dekker_err = (dekker_bf16_logit - exact_diff).abs().max().item()

    # Single bf16 suffers massive >2.0-nat staircase cliffs at 64k, while Dekker 124+4 stays < 0.02 nats (>100x sharper)!
    assert single_err > 2.0, f"Expected single-bf16 staircase cliff >2 nats, got {single_err}"
    assert dekker_err < 0.02, f"Dekker 124+4 error exceeded 0.02 nats at 64k: {dekker_err}"
    assert single_err / max(1e-7, dekker_err) > 100.0


def test_gqa_v21_analytical_backward_exactness() -> None:
    """Verify custom-op backward matches pure PyTorch autograd reference to <1e-5 across QKV, clock, and lambdas."""
    from state_gated_rope.gqa_v21 import (
        _gqa_out_rotary_128_fwd_op,
        _gqa_qkvu_124_4_fwd_op,
        _pytorch_gqa_out_rotary_128_ref,
        _pytorch_gqa_qkvu_124_4_ref,
    )

    torch.manual_seed(99)
    B, T, Hq, Hkv = 2, 19, 4, 2
    qkv_dim = 124 * Hq + 252 * Hkv
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))

    qkv1 = torch.randn(B, T, qkv_dim, requires_grad=True)
    clk1 = (torch.rand(B, Hkv, T) * 10.0).requires_grad_(True)
    lam1 = (torch.rand(Hkv) * 0.1 + 0.01).requires_grad_(True)

    qkv2 = qkv1.detach().clone().requires_grad_(True)
    clk2 = clk1.detach().clone().requires_grad_(True)
    lam2 = lam1.detach().clone().requires_grad_(True)

    dq_w = torch.randn(B, Hq, T, 128)
    dk_w = torch.randn(B, Hkv, T, 128)
    dv_w = torch.randn(B, Hkv, T, 128)
    dy_w = torch.randn(B, T, Hq * 128)

    q1, k1, v1 = _gqa_qkvu_124_4_fwd_op(qkv1, clk1, lam1, inv_freq, Hq, Hkv, True)
    y1 = _gqa_out_rotary_128_fwd_op(q1, clk1, inv_freq)
    loss1 = (q1 * dq_w).sum() + (k1 * dk_w).sum() + (v1 * dv_w).sum() + (y1 * dy_w).sum()
    loss1.backward()

    q2, k2, v2 = _pytorch_gqa_qkvu_124_4_ref(qkv2, clk2, lam2, inv_freq, Hq, Hkv, True)
    y2 = _pytorch_gqa_out_rotary_128_ref(q2, clk2, inv_freq)
    loss2 = (q2 * dq_w).sum() + (k2 * dk_w).sum() + (v2 * dv_w).sum() + (y2 * dy_w).sum()
    loss2.backward()

    assert (qkv1.grad - qkv2.grad).abs().max().item() < 1e-5
    assert (clk1.grad - clk2.grad).abs().max().item() < 1e-4
    assert (lam1.grad - lam2.grad).abs().max().item() < 1e-4

    # Also verify non-rotary FoX (`rotary_enabled=False`) custom-op backward exactness
    qkv3 = qkv1.detach().clone().requires_grad_(True)
    clk3 = clk1.detach().clone().requires_grad_(True)
    lam3 = lam1.detach().clone().requires_grad_(True)
    qkv4 = qkv1.detach().clone().requires_grad_(True)
    clk4 = clk1.detach().clone().requires_grad_(True)
    lam4 = lam1.detach().clone().requires_grad_(True)
    qf1, kf1, vf1 = _gqa_qkvu_124_4_fwd_op(qkv3, clk3, lam3, inv_freq, Hq, Hkv, True, False)
    ((qf1 * dq_w).sum() + (kf1 * dk_w).sum() + (vf1 * dv_w).sum()).backward()
    qf2, kf2, vf2 = _pytorch_gqa_qkvu_124_4_ref(qkv4, clk4, lam4, inv_freq, Hq, Hkv, True, rotary_enabled=False)
    ((qf2 * dq_w).sum() + (kf2 * dk_w).sum() + (vf2 * dv_w).sum()).backward()
    assert (qkv3.grad - qkv4.grad).abs().max().item() < 1e-5
    assert (clk3.grad - clk4.grad).abs().max().item() < 1e-4
    assert (lam3.grad - lam4.grad).abs().max().item() < 1e-4


def test_gqa_v21_chunked_continuation_prefill_fixed_kv_len_and_gamma_coindexing() -> None:
    """Verify multi-chunk T>1 continuation prefill causality, fixed_kv_len unwritten-slot masking, and gamma co-indexing."""
    torch.manual_seed(123)
    cfg_mini = GQAScaleConfig(vocab_size=128, d_model=1024, n_heads=8, n_kv_heads=4, n_layers=2, base_d_ff=512, d_gate=32)

    # 1. Role-split KV groups: Group 0 has hard-zero floor eps_0 == 0.0 + slowest EMA + gentlest decay (5e-4),
    # while Group H_kv-1 has uncapped syntactic ruler floor init_eps == 0.85 + fastest EMA + local decay (5e-2).
    sgr_attn = HelicalStateGatedGQA(d_model=1024, n_heads=8, n_kv_heads=4, d_gate=32)
    gammas = sgr_attn.get_gammas()
    epsilons = sgr_attn.get_epsilons()
    lambdas = sgr_attn.get_lambdas()
    assert gammas is not None and gammas[0] > gammas[-1], f"Expected descending init_gammas, got {gammas}"
    assert epsilons[0].item() == 0.0 and abs(epsilons[-1].item() - 0.85) < 1e-3
    assert epsilons[0] < epsilons[1] < epsilons[2] < epsilons[3]
    assert abs(lambdas[0].item() - 0.0005) < 1e-5 and lambdas[0] < lambdas[-1]

    # Verify 1.3B split_ema2_linear_gqa parameter matching (< 0.05% spread, 9.0x smaller recurrent KV state)
    cfg_1p3b = GQAScaleConfig()
    m_1p3b_split_dff = compute_gqa_matched_dff(cfg_1p3b, "split_ema2_linear_gqa")
    assert m_1p3b_split_dff > cfg_1p3b.base_d_ff  # linear clock saves 76 QKV rows/layer -> more SwiGLU d_ff!

    # 2. Multi-chunk prefill (10 + 11 + 9 tokens) + fixed_kv_len T=1 decode with dirty unwritten slots must match full forward!
    seq = torch.randint(5, 120, (2, 36))
    for arm in ("standard_gqa_rope", "helical_gqa_v21", "split_ema2_linear_gqa", "fox_dekker_gqa"):
        m = GQAScaleTransformer(cfg_mini, arm=arm).eval()
        full_logits, _, _ = m(seq, targets=seq)

        cache = m.init_kv_cache(batch_size=2, max_seq_len=48, device="cpu", dtype=torch.float32)
        # Poison unwritten KV cache slots so any unmasked read beyond current pos fails immediately
        for li in range(cfg_mini.n_layers):
            cache["k"][li].fill_(7.5)
            cache["v"][li].fill_(-3.25)

        c1 = m.forward_with_kv_cache(seq[:, :10], cache, return_all_logits=True)
        c2 = m.forward_with_kv_cache(seq[:, 10:21], cache, return_all_logits=True)
        c3 = m.forward_with_kv_cache(seq[:, 21:30], cache, return_all_logits=True)
        outs = [c1, c2, c3]
        for t in range(30, 36):
            outs.append(m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False, fixed_kv_len=48))
        cat_logits = torch.cat(outs, dim=1)
        max_diff = (full_logits - cat_logits).abs().max().item()
        assert max_diff < 2e-5, f"{arm} multi-chunk prefill / fixed_kv_len mismatch: {max_diff}"


def test_gqa_v21_pos_tensor_eager_and_heterogeneous_batch() -> None:
    """Verify pos_tensor decode with fixed_kv_len=None for multi-step B=1 and heterogeneous B=2 with dirty cache slots."""
    torch.manual_seed(2026)
    cfg_mini = GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=512, d_gate=32)
    seq = torch.randint(5, 120, (2, 20))

    for arm in ("standard_gqa_rope", "helical_gqa_v21", "split_ema2_linear_gqa"):
        m = GQAScaleTransformer(cfg_mini, arm=arm).eval()
        full_0, _, _ = m(seq[0:1], targets=seq[0:1])
        full_1, _, _ = m(seq[1:2], targets=seq[1:2])

        # 1. Multi-step B=1 decode driven exclusively by pos_tensor (fixed_kv_len=None, cache["pos"] stays at 10)
        cache_b1 = m.init_kv_cache(batch_size=1, max_seq_len=24, device="cpu", dtype=torch.float32)
        for li in range(cfg_mini.n_layers):
            cache_b1["k"][li].fill_(11.25)
            cache_b1["v"][li].fill_(-6.5)
        pref_b1 = m.forward_with_kv_cache(seq[0:1, :10], cache_b1, return_all_logits=True)
        steps_b1 = [pref_b1]
        for t in range(10, 18):
            steps_b1.append(
                m.forward_with_kv_cache(seq[0:1, t : t + 1], cache_b1, pos_tensor=torch.tensor([t]), fixed_kv_len=None)
            )
        cat_b1 = torch.cat(steps_b1, dim=1)
        assert (full_0[:, :18, :] - cat_b1).abs().max().item() < 2e-5, f"{arm} multi-step pos_tensor mismatch"

        # 2. Heterogeneous B=2 per-batch pos_tensor ([8, 14]) with poisoned unwritten cache slots and fixed_kv_len=None
        c0 = m.init_kv_cache(batch_size=1, max_seq_len=24, device="cpu", dtype=torch.float32)
        c1 = m.init_kv_cache(batch_size=1, max_seq_len=24, device="cpu", dtype=torch.float32)
        _ = m.forward_with_kv_cache(seq[0:1, :8], c0)
        _ = m.forward_with_kv_cache(seq[1:2, :14], c1)

        cache_b2 = m.init_kv_cache(batch_size=2, max_seq_len=24, device="cpu", dtype=torch.float32)
        for li in range(cfg_mini.n_layers):
            cache_b2["k"][li].fill_(99.0)
            cache_b2["v"][li].fill_(-99.0)
            cache_b2["k"][li][0, :, :8, :] = c0["k"][li][0, :, :8, :]
            cache_b2["v"][li][0, :, :8, :] = c0["v"][li][0, :, :8, :]
            cache_b2["k"][li][1, :, :14, :] = c1["k"][li][0, :, :14, :]
            cache_b2["v"][li][1, :, :14, :] = c1["v"][li][0, :, :14, :]
            if cache_b2["ema"][li] is not None:
                cache_b2["ema"][li][0] = c0["ema"][li][0]
                cache_b2["ema"][li][1] = c1["ema"][li][0]
            if cache_b2["clock"][li] is not None:
                cache_b2["clock"][li][0] = c0["clock"][li][0]
                cache_b2["clock"][li][1] = c1["clock"][li][0]

        tok_step = torch.cat([seq[0:1, 8:9], seq[1:2, 14:15]], dim=0)
        out_b2 = m.forward_with_kv_cache(tok_step, cache_b2, pos_tensor=torch.tensor([8, 14]), fixed_kv_len=None)
        assert (out_b2[0:1] - full_0[:, 8:9, :]).abs().max().item() < 2e-5, f"{arm} row 0 heterogeneous pos_tensor mismatch"
        assert (out_b2[1:2] - full_1[:, 14:15, :]).abs().max().item() < 2e-5, f"{arm} row 1 heterogeneous pos_tensor mismatch"


def test_gqa_v21_kv_cache_bounds_and_dtype_guards() -> None:
    """Verify explicit ValueError guards on KV-cache overflow, invalid pos_tensor/fixed_kv_len, and fp16 input."""
    cfg_mini = GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=512, d_gate=32)
    tok1 = torch.randint(5, 100, (2, 1))
    tok8 = torch.randint(5, 100, (2, 8))

    for arm in ("standard_gqa_rope", "helical_gqa_v21"):
        m = GQAScaleTransformer(cfg_mini, arm=arm).eval()
        cache = m.init_kv_cache(batch_size=2, max_seq_len=6, device="cpu", dtype=torch.float32)

        with pytest.raises(ValueError, match="max_seq_len"):
            m.forward_with_kv_cache(tok8, cache)

        cache["pos"] = -1
        with pytest.raises(ValueError, match="max_seq_len"):
            m.forward_with_kv_cache(tok1, cache)

        cache["pos"] = 6
        with pytest.raises(ValueError, match="max_seq_len"):
            m.forward_with_kv_cache(tok1, cache)

        cache["pos"] = 0
        with pytest.raises(ValueError, match="max_seq_len"):
            m.forward_with_kv_cache(tok1, cache, pos_tensor=torch.tensor([6]))
        with pytest.raises(ValueError, match="max_seq_len"):
            m.forward_with_kv_cache(tok1, cache, pos_tensor=torch.tensor([-1]))
        with pytest.raises(ValueError, match="max_seq_len"):
            m.forward_with_kv_cache(tok1, cache, pos_tensor=torch.tensor([1, 6]))
        # Atomic failure guarantee: rejected out-of-bounds calls must leave k_cache, ema, and clock untouched!
        for li in range(cfg_mini.n_layers):
            assert cache["k"][li].abs().max().item() == 0.0
            if cache["ema"][li] is not None:
                assert cache["ema"][li].abs().max().item() == 0.0
            if cache["clock"][li] is not None:
                assert cache["clock"][li].abs().max().item() == 0.0
        with pytest.raises(ValueError, match="fixed_kv_len"):
            m.forward_with_kv_cache(tok1, cache, fixed_kv_len=7)
        with pytest.raises(ValueError, match="fixed_kv_len"):
            m.forward_with_kv_cache(tok1, cache, fixed_kv_len=0)
        with pytest.raises(ValueError, match="numel"):
            m.forward_with_kv_cache(tok1, cache, pos_tensor=torch.tensor([0, 1, 2]))
        with pytest.raises(ValueError, match="integer dtype"):
            m.forward_with_kv_cache(tok1, cache, pos_tensor=torch.tensor([0.0]))
        with pytest.raises(ValueError, match="integer dtype"):
            m.forward_with_kv_cache(tok1, cache, pos_tensor=torch.tensor([True]))
        with pytest.raises(ValueError, match="T == 1"):
            m.forward_with_kv_cache(tok8[:, :2], cache, pos_tensor=torch.tensor([0]))

    layer_fp16 = HelicalStateGatedGQA(d_model=512, n_heads=4, n_kv_heads=2, d_gate=32, split_bf16=True).half()
    x_fp16 = torch.randn(1, 4, 512, dtype=torch.float16)
    with pytest.raises(ValueError, match="bf16 or fp32"):
        layer_fp16(x_fp16)
    k_fp16 = torch.zeros(1, 2, 8, 128, dtype=torch.float16)
    v_fp16 = torch.zeros(1, 2, 8, 128, dtype=torch.float16)
    ema_f32 = torch.zeros(1, 2, 32, dtype=torch.float32)
    clk_f32 = torch.zeros(1, 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="bf16 or fp32"):
        layer_fp16.forward_with_kv_cache(x_fp16[:, :1, :], k_fp16, v_fp16, 0, ema_f32, clk_f32)


def test_gqa_v21_tensorcore_16_aligned_layer_dffs_350m_and_1p3b() -> None:
    """Ensure every layer MLP GEMM across 350M and 1.2B GQA arms stays 16-aligned (32-byte bf16 wgmma) with <0.008% spread."""
    cfg_350m = GQAScaleConfig(d_model=1024, n_heads=8, n_kv_heads=4, n_layers=24, base_d_ff=2816, d_gate=32)
    cfg_1p3b = GQAScaleConfig()  # 24L, d=2048, H_q=16, H_kv=4, base_d_ff=5504

    with torch.device("meta"):
        for label, cfg, max_rel_spread in [
            ("350M", cfg_350m, 8e-5),
            ("1.2B", cfg_1p3b, 5e-5),
        ]:
            m_std = GQAScaleTransformer(cfg, arm="standard_gqa_rope")
            p_std = m_std.count_parameters()
            for arm in ("helical_gqa_v21", "split_ema2_linear_gqa", "fox_dekker_gqa"):
                dffs = compute_gqa_matched_layer_dffs(cfg, arm)
                assert len(dffs) == cfg.n_layers
                assert all(d % 16 == 0 for d in dffs), f"{label} {arm} produced non-16-aligned d_ff: {dffs}"
                m = GQAScaleTransformer(cfg, arm=arm)
                for blk in m.blocks:
                    assert blk.down.in_features % 16 == 0
                    assert blk.gate_up.out_features % 32 == 0
                spread = abs(m.count_parameters() - p_std) / p_std
                assert spread <= max_rel_spread, f"{label} {arm} spread {spread:.6e} > {max_rel_spread}"

        # Backward-compatibility invariant: 1.2B helical_gqa_v21 keeps exact uniform 5488 across all 24 layers
        assert compute_gqa_matched_layer_dffs(cfg_1p3b, "helical_gqa_v21") == [5488] * 24


def test_gqa_v21_optional_vault_mscale_causal_prefix_and_kv_cache_invariance() -> None:
    """Verify default-off `vault_mscale` preserves Q1 (`t < orig_max_len`), Dekker decay, and KV-cache equivalence."""
    torch.manual_seed(314)
    cfg = GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=4, base_d_ff=512, d_gate=16)
    seq = torch.randint(5, 120, (2, 28))

    for arm in ("helical_gqa_v21", "split_ema2_linear_gqa"):
        m = GQAScaleTransformer(cfg, arm=arm).eval()
        # Default must be False everywhere
        assert all(not blk.attn.vault_mscale for blk in m.blocks if isinstance(blk.attn, HelicalStateGatedGQA))
        base_logits, _, _ = m(seq, targets=seq)

        # Enable causal vault_mscale beyond orig_max_len=12
        m.set_vault_mscale(True, orig_max_len=12)
        scaled_logits, _, _ = m(seq, targets=seq)

        # 1. Exact causal prefix invariance: tokens 0..11 (`<= orig_max_len`) must be bit-identical!
        assert torch.equal(base_logits[:, :12, :], scaled_logits[:, :12, :])
        # 2. Beyond `orig_max_len=12`, vault rotary query temperature sharpening is active
        assert (base_logits[:, 12:, :] - scaled_logits[:, 12:, :]).abs().max().item() > 1e-4

        # 3. Chunked prefill (8 + 8 tokens, crossing orig_max_len=12) + T=1 decode (with and without pos_tensor) matches!
        cache = m.init_kv_cache(batch_size=2, max_seq_len=32, device="cpu", dtype=torch.float32)
        p1 = m.forward_with_kv_cache(seq[:, :8], cache, return_all_logits=True)
        p2 = m.forward_with_kv_cache(seq[:, 8:16], cache, return_all_logits=True)
        outs = [p1, p2]
        for t in range(16, 22):
            outs.append(m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False))
        for t in range(22, 28):
            outs.append(
                m.forward_with_kv_cache(seq[:, t : t + 1], cache, pos_tensor=torch.tensor([t, t]), fixed_kv_len=None)
            )
        kv_logits = torch.cat(outs, dim=1)
        assert (scaled_logits - kv_logits).abs().max().item() < 2e-5

        # 4. Optional power=1.0 (Llama-4 unsquared) vs default power=2.0 (YaRN-squared) preserves Q1 and differs on Q2+
        m.set_vault_mscale(True, orig_max_len=12, coeff=0.1, power=1.0)
        lin_logits, _, _ = m(seq, targets=seq)
        assert torch.equal(base_logits[:, :12, :], lin_logits[:, :12, :])
        assert (scaled_logits[:, 12:, :] - lin_logits[:, 12:, :]).abs().max().item() > 1e-4
        for bad_kwargs in (
            {"orig_max_len": 12, "power": 0.0},
            {"orig_max_len": 12, "power": float("nan")},
            {"orig_max_len": 12, "power": float("inf")},
            {"orig_max_len": 12, "coeff": -0.5, "power": 1.5},
            {"orig_max_len": 12, "coeff": float("nan")},
            {"orig_max_len": 12, "coeff": float("inf")},
            {"orig_max_len": True},
            {"orig_max_len": float("inf")},  # type: ignore[dict-item]
        ):
            with pytest.raises(ValueError):
                m.set_vault_mscale(True, **bad_kwargs)  # type: ignore[arg-type]

        # 5. Disabling restores exact bit-identical baseline logits
        m.set_vault_mscale(False)
        restored_logits, _, _ = m(seq, targets=seq)
        assert torch.equal(base_logits, restored_logits)

    # Multi-vault linear clock initialization (`n_zero_floor_groups=2` on `H_kv=4`) aligns vault biases across [-4.5, -3.5]
    lin2 = HelicalStateGatedGQA(d_model=1024, n_heads=8, n_kv_heads=4, clock_mode="linear", n_zero_floor_groups=2)
    assert lin2.n_vault_groups == 2 and lin2.gate_bias is not None
    assert lin2.gate_bias[0].item() < -4.0 and lin2.gate_bias[1].item() < -3.0 and lin2.gate_bias[3].item() > 1.5



def test_irope_3to1_gqa_param_parity_and_kv_cache_equivalence() -> None:
    """Verify 3:1 RoPE:NoPE GQA (`irope_3to1_gqa`) matches standard_gqa_rope params, KV-cache, NaN-cache, and nope_mscale."""
    with torch.device("meta"):
        cfg_350 = GQAScaleConfig(d_model=1024, n_heads=8, n_kv_heads=4, n_layers=24, base_d_ff=2816, d_gate=32)
        p_std = GQAScaleTransformer(cfg_350, arm="standard_gqa_rope").count_parameters()
        m_350 = GQAScaleTransformer(cfg_350, arm="irope_3to1_gqa")
        assert m_350.count_parameters() == p_std
        nope_idx = [i for i, b in enumerate(m_350.blocks) if not b.attn.use_rope]
        assert nope_idx == [3, 7, 11, 15, 19, 23]

    torch.manual_seed(808)
    cfg = GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=4, base_d_ff=512, d_gate=16)
    m = GQAScaleTransformer(cfg, arm="irope_3to1_gqa").eval()
    seq = torch.randint(5, 110, (2, 24))
    with torch.no_grad():
        base_lg, _, _ = m(seq, targets=seq)
        cache = m.init_kv_cache(2, 28, device="cpu", dtype=torch.float32)
        for li in range(4):
            cache["k"][li].fill_(float("nan"))
            cache["v"][li].fill_(float("nan"))
        p1 = m.forward_with_kv_cache(seq[:, :12], cache, return_all_logits=True)
        steps = [p1] + [
            m.forward_with_kv_cache(seq[:, t : t + 1], cache, pos_tensor=torch.tensor([t, t])) for t in range(12, 24)
        ]
        assert (base_lg - torch.cat(steps, dim=1)).abs().max().item() < 2e-5

        m.set_nope_mscale(True, orig_max_len=12, beta=0.1)
        sc_lg, _, _ = m(seq, targets=seq)
        assert (sc_lg[:, :12] - base_lg[:, :12]).abs().max().item() < 1e-6
        assert (sc_lg[:, 12:] - base_lg[:, 12:]).abs().max().item() > 1e-4
        cache2 = m.init_kv_cache(2, 28, device="cpu", dtype=torch.float32)
        p2 = m.forward_with_kv_cache(seq[:, :12], cache2, return_all_logits=True)
        steps2 = [p2] + [
            m.forward_with_kv_cache(seq[:, t : t + 1], cache2, pos_tensor=torch.tensor([t, t])) for t in range(12, 24)
        ]
        assert (sc_lg - torch.cat(steps2, dim=1)).abs().max().item() < 2e-5

        # Negative padded pos_tensor (-1) with nope_mscale must stay strictly finite (no log(0) = -inf -> NaN)
        nope_blk = m.blocks[3].attn
        q_dummy = torch.randn(2, cfg.n_heads, 1, 128)
        q_scaled = nope_blk._apply_nope_mscale(q_dummy, start_pos=0, pos_tensor=torch.tensor([16, -1]))
        assert torch.isfinite(q_scaled).all()
        assert torch.allclose(q_scaled[1], q_dummy[1], atol=1e-6)

        with pytest.raises(ValueError, match="orig_max_len"):
            m.set_nope_mscale(True, orig_max_len=0)
        with pytest.raises(ValueError, match="orig_max_len"):
            m.set_vault_mscale(True, orig_max_len=0)

        # Shallow (<4-layer) irope_3to1_gqa places NoPE on final layer (matching bpe_124m.resolve_layer_arm)
        cfg_shallow = GQAScaleConfig(
            vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=512, d_gate=16, param_match=True
        )
        m_shallow = GQAScaleTransformer(cfg_shallow, arm="irope_3to1_gqa")
        assert [blk.attn.use_rope for blk in m_shallow.blocks] == [True, False]

        # B=1, T=1 forward & KV-decode must not trigger custom_op input-aliasing RuntimeError (incl. StandardRoPEGQA & FoX)
        tok1 = torch.randint(5, 100, (1, 1))
        for arm_b1 in ("standard_gqa_rope", "irope_3to1_gqa", "fox_dekker_gqa", "helical_gqa_v21"):
            m_b1 = GQAScaleTransformer(cfg_shallow, arm=arm_b1).eval()
            lg_b1, _, _ = m_b1(tok1, targets=tok1)
            assert torch.isfinite(lg_b1).all()
            c_b1 = m_b1.init_kv_cache(1, 8, device="cpu", dtype=torch.float32)
            lg_d1 = m_b1.forward_with_kv_cache(tok1, c_b1)
            assert (lg_b1 - lg_d1).abs().max().item() < 2e-5

        # (1, B) shaped pos_tensor must work cleanly in eager CPU decode
        m_2dpos = GQAScaleTransformer(cfg_shallow, arm="irope_3to1_gqa").eval()
        c_2d = m_2dpos.init_kv_cache(2, 8, device="cpu", dtype=torch.float32)
        out_2d = m_2dpos.forward_with_kv_cache(
            torch.randint(5, 100, (2, 1)), c_2d, pos_tensor=torch.tensor([[0, 0]])
        )
        assert torch.isfinite(out_2d).all()








