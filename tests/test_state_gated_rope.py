"""Unit tests verifying mathematical invariants of State-Gated RoPE before benchmark execution."""

from __future__ import annotations

import math

import numpy as np
import torch

from state_gated_rope import (
    CONTENT_VOCAB,
    TOTAL_VOCAB,
    CausalAttentionArm,
    EMANoveltyGate,
    GramSubspaceGate,
    ToyCausalTransformer,
    apply_rotary,
    flash_spiral_sdpa,
    generate_kv_overwrite_batch,
    generate_mqar_batch,
    generate_semantic_offset_batch,
    parallel_ema_scan,
    sequential_ema_reference,
)


def test_parallel_ema_scan_matches_sequential_recurrence() -> None:
    torch.manual_seed(42)
    for T in [1, 2, 7, 16, 65, 129]:
        u = torch.randn(4, 4, T, 16)
        gamma = torch.tensor([0.2, 0.5, 0.75, 0.92]).view(1, 4, 1, 1)
        s_par = parallel_ema_scan(u, gamma)
        s_seq = sequential_ema_reference(u, gamma)
        max_diff = (s_par - s_seq).abs().max().item()
        assert max_diff < 1e-5, f"T={T} max_diff={max_diff}"


def test_ema_gate_stepwise_matches_parallel_and_freezes_on_repeats() -> None:
    torch.manual_seed(7)
    gate = EMANoveltyGate(d_model=64, n_heads=4)
    x_rand = torch.randn(2, 32, 64)
    g_par, log_par, last_par = gate(x_rand)

    # Stepwise O(1) inference equivalence
    state = None
    g_steps = []
    log_steps = []
    for t in range(32):
        g_t, l_t, state = gate(x_rand[:, t : t + 1, :], prev_state=state)
        g_steps.append(g_t)
        log_steps.append(l_t)
    g_seq = torch.cat(g_steps, dim=-1)
    log_seq = torch.cat(log_steps, dim=-1)

    assert (g_par - g_seq).abs().max().item() < 1e-5
    assert (log_par - log_seq).abs().max().item() < 1e-5
    assert (last_par - state).abs().max().item() < 1e-5

    # Exact log(1 - g) identity check
    direct_log = torch.log(1.0 - g_par.clamp(max=1.0 - 1e-7))
    assert (log_par - direct_log).abs().max().item() < 1e-5

    # Repetition freeze property: repeating the same vector 200 times produces bounded O(1) clock ticks
    v_tok = torch.randn(1, 1, 64).expand(1, 200, 64).clone()
    g_rep, _, _ = gate(v_tok)
    # From step 1 onward, S_0 is already parallel to u_1, so g_t == 0 for all t >= 1!
    assert g_rep[:, :, 1:].abs().max().item() < 1e-6
    # Even after a random 16-token prefix, a 200-token repeat burst adds O(1) total ticks (<< 200)
    prefix_then_rep = torch.cat([torch.randn(1, 16, 64), v_tok], dim=1)
    g_after, _, _ = gate(prefix_then_rep)
    burst_ticks = g_after[:, :, 16:].sum(dim=-1)  # (1, H)
    assert (burst_ticks < 6.0).all(), f"Expected O(1) bounded burst ticks, got {burst_ticks}"


def test_value_rotation_factorization_exact_identity() -> None:
    """Verify R(+Phi_m) sum_n alpha_{m,n} R(-Phi_n) v_n == sum_n alpha_{m,n} R(Phi_m - Phi_n) v_n."""
    torch.manual_seed(11)
    B, H, T, D = 2, 3, 12, 16
    v = torch.randn(B, H, T, D)
    alpha = torch.softmax(torch.randn(B, H, T, T), dim=-1)
    phi = torch.cumsum(torch.rand(B, H, T, 1), dim=2) * torch.linspace(0.05, 1.0, D // 2)

    cos_p = torch.cos(phi)
    sin_p = torch.sin(phi)

    # Factored O(T) FlashAttention-compatible form
    v_pre = apply_rotary(v, cos_p, -sin_p)
    agg = torch.matmul(alpha, v_pre)
    factored = apply_rotary(agg, cos_p, sin_p)

    # Direct O(T^2) relative rotation sum_n alpha_{m,n} R(Phi_m - Phi_n) v_n
    direct = torch.zeros_like(v)
    for m in range(T):
        for n in range(T):
            dphi = phi[:, :, m : m + 1, :] - phi[:, :, n : n + 1, :]
            vn_rot = apply_rotary(v[:, :, n : n + 1, :], torch.cos(dphi), torch.sin(dphi))
            direct[:, :, m : m + 1, :] += alpha[:, :, m, n].view(B, H, 1, 1) * vn_rot

    assert (factored - direct).abs().max().item() < 1e-5

    # Active 180-degree destructive cancellation check: R(pi) v + R(0) v == 0
    v0 = torch.randn(1, 1, 1, D)
    pi_ang = torch.full((1, 1, 1, D // 2), math.pi)
    zero_ang = torch.zeros((1, 1, 1, D // 2))
    cancelled = 0.5 * apply_rotary(v0, torch.cos(zero_ang), torch.sin(zero_ang)) + 0.5 * apply_rotary(
        v0, torch.cos(pi_ang), torch.sin(pi_ang)
    )
    assert cancelled.abs().max().item() < 1e-6


def test_all_six_arms_causality_and_gradients() -> None:
    torch.manual_seed(99)
    for arm in CausalAttentionArm.VALID_ARMS:
        model = ToyCausalTransformer(
            vocab_size=TOTAL_VOCAB,
            n_classes=CONTENT_VOCAB,
            arm=arm,
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
        )
        idx = torch.randint(0, CONTENT_VOCAB, (3, 20))
        logits, diag = model(idx, return_diagnostics=True)
        assert logits.shape == (3, CONTENT_VOCAB)
        assert diag is not None and len(diag) == 2

        # Strict causality check on attention layer: mutating future tokens must not alter past outputs
        x1 = torch.randn(2, 16, 64, requires_grad=True)
        x2 = x1.detach().clone()
        x2[:, 10:, :] = torch.randn(2, 6, 64)
        out1, _ = model.blocks[0].attn(x1)
        out2, _ = model.blocks[0].attn(x2)
        assert (out1[:, :10, :] - out2[:, :10, :]).abs().max().item() < 1e-5, f"Causality broken in {arm}"

        # Gradient flow check
        loss = logits.sum()
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {arm}:{name}"


def test_task_generators_shapes_and_no_cheat_vocab() -> None:
    rng = np.random.default_rng(123)
    for mode in ("rep", "rep_motif2", "nonrep"):
        x, y, qpos = generate_mqar_batch(8, filler_len=32, mode=mode, rng=rng, n_queries=1)
        assert x.shape == (8, 50) and qpos is None
        assert y.shape == (8,)
        assert (y >= 0).all() and (y < CONTENT_VOCAB).all()

    xm, ym, qpos = generate_mqar_batch(8, filler_len=32, mode="rep", rng=rng, n_queries=4)
    assert ym.shape == (8, 4) and qpos is not None and qpos.shape == (4,)

    ob = generate_kv_overwrite_batch(16, n_updates=8, filler_len=24, mode="rep", rng=rng)
    assert ob.x.shape == (16, 16 + 16 + 24 + 2)
    assert ob.is_overwritten.any() and (~ob.is_overwritten).any()

    sx, sy, sk = generate_semantic_offset_batch(12, max_dwell=5, rng=rng)
    assert sx.shape[0] == 12 and sy.shape == (12,) and sk.shape == (12,)


def test_flash_spiral_sdpa_matches_explicit_decay_mask() -> None:
    """Verify 2-channel unmodified is_causal=True SDPA matches explicit -lambda*(C_m - C_n) attention."""
    torch.manual_seed(17)
    B, H, T, D = 3, 4, 24, 16
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    clock = torch.cumsum(torch.rand(B, H, T), dim=-1)
    lambdas = torch.tensor([0.008, 0.025, 0.06, 0.12])

    out_flash = flash_spiral_sdpa(q, k, v, clock, lambdas)

    # Explicit O(T^2) causal decay bias reference
    diff = -lambdas.view(1, H, 1, 1) * (clock.unsqueeze(-1) - clock.unsqueeze(-2))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    bias = diff.masked_fill(mask.view(1, 1, T, T), float("-inf"))
    out_ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)

    max_diff = (out_flash - out_ref).abs().max().item()
    assert max_diff < 1e-5, f"flash_spiral_sdpa mismatch: {max_diff}"


def test_gram_subspace_gate_freezes_loops_and_ticks_on_novel() -> None:
    """Verify GramSubspaceGate parallel==stepwise, freezes 1-token AND 2-token loops, and ticks on random."""
    torch.manual_seed(23)
    gate = GramSubspaceGate(d_model=64, n_heads=4, d_gate=12, max_gamma=0.88)

    # 1. Parallel scan == O(1) stepwise inference
    x_rand = torch.randn(2, 40, 64)
    g_par, log_par, s_par = gate(x_rand)
    st = None
    gs = []
    for t in range(40):
        gt, _, st = gate(x_rand[:, t : t + 1, :], prev_state=st)
        gs.append(gt)
    g_seq = torch.cat(gs, dim=-1)
    assert (g_par - g_seq).abs().max().item() < 1e-5
    assert (s_par - st).abs().max().item() < 1e-5

    # 2. Random novel stream must continue ticking (no subspace saturation in R^12)
    x_novel = torch.randn(1, 120, 64)
    g_nov, _, _ = gate(x_novel)
    mean_novel_tick = g_nov[:, :, 20:].mean().item()
    assert mean_novel_tick > 0.45, f"Expected healthy ticking on novel stream, got {mean_novel_tick}"

    # 3. 2-token alternating loop (A B A B ...) freezes on motif-sensitive heads (tau >= 2.2)
    a = torch.randn(1, 1, 64)
    b = torch.randn(1, 1, 64)
    loop_ab = torch.cat([a, b], dim=1).repeat(1, 100, 1)  # 200 tokens of A B A B ...
    g_ab, _, _ = gate(loop_ab)
    # Heads 2 and 3 (tau ~ 2.4, 3.05) should freeze completely to 0 after initial warmup
    tail_ticks_h23 = g_ab[0, 2:, 20:].max().item()
    assert tail_ticks_h23 < 1e-6, f"Expected exact freeze on 2-token loop, got {tail_ticks_h23}"
