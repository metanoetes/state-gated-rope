"""Unit tests for the 12-layer / 124M-scale BPE State-Gated RoPE module (`bpe_124m.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from bpe_124m import (
    CausalBPETransformer,
    FastEMANoveltyGate,
    FastGramSubspaceGate,
    ScaleAttentionArm,
    ScaleLMConfig,
    build_bpe_kv_overwrite_batch,
    chunked_ema_prev_scan,
    flash_spiral_sdpa_aligned,
    summarize_deep_clock_hierarchy,
)
from state_gated_rope import sequential_ema_reference


def test_chunked_ema_prev_scan_matches_sequential_across_chunk_boundaries() -> None:
    """Verify two-level chunked BLAS scan matches step-by-step recurrence across multi-chunk T."""
    torch.manual_seed(101)
    for T in [1, 17, 128, 129, 256, 391, 520]:
        u = torch.randn(2, 4, T, 16)
        gamma = torch.tensor([0.18, 0.50, 0.81, 0.92])
        s_prev, last_state = chunked_ema_prev_scan(u, gamma, chunk_size=64)

        s_seq = sequential_ema_reference(u, gamma.view(1, 4, 1, 1))
        zero_first = torch.zeros(2, 4, 1, 16)
        expected_prev = torch.cat([zero_first, s_seq[:, :, :-1, :]], dim=2)
        expected_last = s_seq[:, :, -1, :]

        assert (s_prev - expected_prev).abs().max().item() < 1e-5, f"T={T} s_prev mismatch"
        assert (last_state - expected_last).abs().max().item() < 1e-5, f"T={T} last_state mismatch"


def test_flash_spiral_sdpa_aligned_matches_explicit_causal_decay() -> None:
    """Verify 16-aligned (`64 -> 80`) FlashAttention spiral trick matches exact O(T^2) decay mask."""
    torch.manual_seed(202)
    B, H, T, D = 2, 4, 33, 64
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    clock = torch.cumsum(torch.rand(B, H, T), dim=-1)
    lambdas = torch.tensor([0.005, 0.02, 0.05, 0.10])

    out_aligned = flash_spiral_sdpa_aligned(q, k, v, clock, lambdas, align_multiple=16)

    diff = -lambdas.view(1, H, 1, 1) * (clock.unsqueeze(-1) - clock.unsqueeze(-2))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    bias = diff.masked_fill(mask.view(1, 1, T, T), float("-inf"))
    out_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)

    assert (out_aligned - out_ref).abs().max().item() < 1e-5


def test_124m_config_parameter_matching_and_causality() -> None:
    """Verify 124M parameter matching (<0.02% spread) and strict causality on all scale arms."""
    cfg_124m = ScaleLMConfig()  # 12L, d=768, H=12, V=50304 -> ~124.4M params
    # Compute exact parameter counts analytically via lightweight meta device!
    counts = {}
    for arm in ScaleAttentionArm.VALID_ARMS:
        with torch.device("meta"):
            m = CausalBPETransformer(cfg_124m, arm=arm)
            counts[arm] = m.count_parameters()

    base_p = counts["standard_rope"]
    assert 120_000_000 < base_p < 130_000_000, f"Unexpected 124M param count: {base_p}"
    for arm, p in counts.items():
        rel_diff = abs(p - base_p) / base_p
        assert rel_diff < 0.0002, f"Param mismatch on {arm}: {p} vs {base_p} ({rel_diff:.6f})"

    # Small real-tensor causality + gradient check across all arms
    cfg_mini = ScaleLMConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=3, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    for arm in ScaleAttentionArm.VALID_ARMS:
        model = CausalBPETransformer(cfg_mini, arm=arm)
        x1 = torch.randint(0, 256, (2, 40))
        x2 = x1.clone()
        x2[:, 25:] = torch.randint(0, 256, (2, 15))

        logits1, _, _ = model(x1, targets=x1)
        logits2, _, _ = model(x2, targets=x2)
        assert (logits1[:, :25, :] - logits2[:, :25, :]).abs().max().item() < 1e-5, f"Causality broken on {arm}"

        _, loss, diag = model(x1, targets=x1, return_diagnostics=True)
        assert loss is not None and diag is not None and len(diag) == 3
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad {arm}:{name}"


def test_bpe_kv_overwrite_and_deep_clock_diagnostics() -> None:
    rng = np.random.default_rng(7)
    filler = rng.integers(10, 200, size=5000, dtype=np.uint16)
    x, y, stale = build_bpe_kv_overwrite_batch(
        filler_tokens=filler,
        key_tokens=list(range(200, 210)),
        val_tokens=list(range(210, 220)),
        cue_prefix=[221, 222],
        cue_assign=[223],
        cue_query=[224, 222],
        batch_size=4,
        target_seq_len=256,
        n_keys=6,
        n_updates=8,
        filler_mode="prose",
        query_split="overwritten",
        rng=rng,
    )
    assert x.shape == (4, 256) and y.shape == (4,)
    assert all(len(s) >= 1 and int(y[i].item()) not in s for i, s in enumerate(stale))

    cfg_mini = ScaleLMConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=4, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    model = CausalBPETransformer(cfg_mini, arm="v2_spiral_qkv")
    bm = (torch.rand(4, 256) > 0.8).float()
    report = summarize_deep_clock_hierarchy(model, x, boundary_mask=bm)
    assert report["has_learned_gate"] is True
    assert report["n_layers"] == 4
    assert "boundary_ratio" in report["layers"][0]


def test_package_reexports_and_per_position_loss() -> None:
    import state_gated_rope as sgr
    from modal_fineweb_124m import evaluate_per_position_lm_loss

    assert sgr.ScaleAttentionArm is ScaleAttentionArm
    assert sgr.CausalBPETransformer is CausalBPETransformer
    assert sgr.ScaleLMConfig is ScaleLMConfig
    assert sgr.FastEMANoveltyGate is FastEMANoveltyGate
    assert sgr.FastGramSubspaceGate is FastGramSubspaceGate

    cfg_mini = ScaleLMConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=2, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    model = sgr.CausalBPETransformer(cfg_mini, arm="v2_spiral_62_2")
    rng = np.random.default_rng(11)
    val_toks = rng.integers(0, 250, size=2048, dtype=np.uint16)
    for pos in (350, 700, 1050, 1400):
        val_toks[pos] = 255
    pp = evaluate_per_position_lm_loss(
        model, val_tokens=val_toks, seq_len=128, batch_size=2, n_seqs=6, device="cpu", use_bf16=False, eot_token_id=255
    )
    assert pp["seq_len"] == 128
    assert len(pp["stream_quarter_means_nats"]) == 4
    assert pp.get("n_single_doc_seqs", 0) >= 4


def test_kv_cached_decode_yarn_ntk_and_prefix_symmetry() -> None:
    torch.manual_seed(303)
    cfg_mini = ScaleLMConfig(
        vocab_size=128, d_model=64, n_heads=4, n_layers=3, base_d_ff=128, d_gate_ema=16, d_gate_gram=6
    )

    # 1. Exact prefill + T=1 step-by-step KV-cached decode == full parallel forward
    seq = torch.randint(5, 120, (2, 32))
    for arm in ("standard_rope", "fixed_spiral_62_2", "v2_spiral_62_2"):
        m = CausalBPETransformer(cfg_mini, arm=arm).eval()
        full_logits, _, _ = m(seq, targets=seq)

        cache = m.init_kv_cache(batch_size=2, max_seq_len=32, device="cpu", dtype=torch.float32)
        pref = m.forward_with_kv_cache(seq[:, :12], cache, return_all_logits=True)
        outs = [pref]
        for t in range(12, 32):
            outs.append(m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False))
        cat_logits = torch.cat(outs, dim=1)
        max_diff = (full_logits - cat_logits).abs().max().item()
        assert max_diff < 1e-5, f"KV-cache mismatch on {arm}: {max_diff}"

    # 2. Zero-shot Dynamic-NTK and YaRN scaling execute cleanly at 2x length
    m_std = CausalBPETransformer(cfg_mini, arm="standard_rope").eval()
    x_long = torch.randint(5, 120, (2, 64))
    logits_raw, _, _ = m_std(x_long, targets=x_long)
    for scale_mode in ("dynamic_ntk", "yarn"):
        m_std.set_rope_scaling(scale_mode, orig_max_len=32)
        logits_scaled, _, _ = m_std(x_long, targets=x_long)
        assert torch.isfinite(logits_scaled).all()
        assert (logits_scaled - logits_raw).abs().max().item() > 1e-4

    # 3. Proposition 1: Homogeneous prefix `a^8` without BOS vs. with BOS
    m_sgr = CausalBPETransformer(cfg_mini, arm="v2_spiral_62_2").eval()
    hom_no_bos = torch.full((1, 8), 42, dtype=torch.long)
    l_nobos, _, _ = m_sgr(hom_no_bos, targets=hom_no_bos)
    assert (l_nobos[0] - l_nobos[0, 0:1]).abs().max().item() < 1e-5

    hom_bos = torch.cat([torch.tensor([[1]]), hom_no_bos], dim=1)
    l_bos, _, _ = m_sgr(hom_bos, targets=hom_bos)
    assert (l_bos[0, 2] - l_bos[0, 1]).abs().max().item() > 1e-4


def test_dekker_60_4_gradcheck_bf16_precision_and_zero_dead_weights() -> None:
    from bpe_124m import _fused_qkv_dekker_60_4_fwd_op

    torch.manual_seed(404)
    # 1. Exact fp64 finite-difference gradcheck on Dekker custom op (rotary=True and rotary=False)
    B, T, H, D = 2, 5, 2, 16  # C_tot = 3*16 - 8 = 40
    qkv64 = torch.randn(B, T, H, 3 * D - 8, dtype=torch.float64, requires_grad=True)
    clk64 = torch.cumsum(torch.rand(B, H, T, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    lam64 = (0.05 + 0.1 * torch.rand(H, dtype=torch.float64)).detach().requires_grad_(True)
    inv_f = (1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float64) / D)))
    for rot_flag in (True, False):
        assert torch.autograd.gradcheck(
            lambda qkv_in, c_in, l_in: _fused_qkv_dekker_60_4_fwd_op(qkv_in, c_in, l_in, inv_f, rot_flag),
            (qkv64, clk64, lam64),
            eps=1e-6,
            atol=1e-5,
        )

    # 2. Dekker double-bf16 eliminates staircase quantization & 8000-clamp cutoff out to T=16,384
    T_long = 512
    c_huge = torch.linspace(9000.0, 16384.0, steps=T_long, dtype=torch.float32).view(1, 1, T_long)
    zero_qkv = torch.zeros((1, T_long, 1, 3 * 64 - 8), dtype=torch.bfloat16)
    inv64 = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    for lam_val, tol in ((0.08, 0.02), (0.25, 0.05)):
        lam_f = torch.tensor([lam_val], dtype=torch.float32)
        q_bf, k_bf, _ = _fused_qkv_dekker_60_4_fwd_op(zero_qkv, c_huge, lam_f, inv64, False)
        scores_bf16_in = torch.matmul(q_bf.float(), k_bf.float().transpose(-1, -2)) / 8.0
        exact_decay = -lam_f[0] * (c_huge[0, 0].unsqueeze(-1) - c_huge[0, 0].unsqueeze(-2))
        causal_err = torch.tril(scores_bf16_in[0, 0] - exact_decay).abs().max().item()
        assert causal_err < tol, f"Dekker bf16 decay error too large at lam={lam_val}: {causal_err}"

    # 3. Zero dead QKV weights + chunked continuation prefill + T=1 decode + true_dynamic_yarn Q1 invariance
    cfg_mini = ScaleLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=3, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    seq = torch.randint(5, 120, (2, 28))
    for arm in (
        "v2_spiral_dekker_60_4",
        "v21_floor_dekker_60_4",
        "hybrid_dekker_60_4",
        "split_ema2_unary10_dekker_60_4",
        "unary_spiral_dekker_60_4",
        "fox_dekker_scalar",
    ):
        m = CausalBPETransformer(cfg_mini, arm=arm)
        full_logits, loss, _ = m(seq, targets=seq)
        assert loss is not None
        loss.backward()
        for blk in m.blocks:
            row_grad_norm = blk.attn.qkv.weight.grad.abs().sum(dim=-1)
            assert (row_grad_norm > 0).all(), f"Dead QKV weight row found in {arm}"

        m.eval()
        full_eval, _, _ = m(seq, targets=seq)
        cache = m.init_kv_cache(2, 28, device="cpu", dtype=torch.float32)
        if arm == "split_ema2_unary10_dekker_60_4":
            # Verify shallow layers keep EMA state while deep layer omits EMA state (1-float/head clock only)
            assert cache["ema"][0] is not None and cache["ema"][1] is not None and cache["ema"][2] is None
        p1 = m.forward_with_kv_cache(seq[:, :10], cache, return_all_logits=True)
        p2 = m.forward_with_kv_cache(seq[:, 10:20], cache, return_all_logits=True)  # tests T>1 continuation!
        steps = [p1, p2]
        for t in range(20, 28):
            steps.append(m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False))
        cat_eval = torch.cat(steps, dim=1)
        assert (full_eval - cat_eval).abs().max().item() < 1e-5, f"Chunked+step KV mismatch on {arm}"

    # Verify v21_floor breaks BOS-free homogeneous prefix symmetry `a^8` immediately
    m_v21 = CausalBPETransformer(cfg_mini, arm="v21_floor_dekker_60_4").eval()
    hom8 = torch.full((1, 8), 42, dtype=torch.long)
    l_v21, _, _ = m_v21(hom8, targets=hom8)
    assert (l_v21[0, 2] - l_v21[0, 1]).abs().max().item() > 1e-4

    m_std = CausalBPETransformer(cfg_mini, arm="standard_rope").eval()
    x_long = torch.randint(5, 120, (2, 64))
    raw_64, _, _ = m_std(x_long, targets=x_long)
    m_std.set_rope_scaling("true_dynamic_yarn", orig_max_len=32)
    dyn_64, _, _ = m_std(x_long, targets=x_long)
    # Q1 (positions < 32) must have ZERO distortion under true per-position Dynamic-YaRN!
    assert (dyn_64[:, :32, :] - raw_64[:, :32, :]).abs().max().item() < 1e-6

    # Verify `.bfloat16()` preserves fp32 `inv_freq` and `ones_lambda` on 124M scale arms!
    for arm in ("standard_rope", "v2_spiral_dekker_60_4", "fox_dekker_scalar"):
        m_bf = CausalBPETransformer(cfg_mini, arm=arm).bfloat16()
        for blk in m_bf.blocks:
            assert blk.attn.inv_freq.dtype == torch.float32
            if hasattr(blk.attn, "ones_lambda") and blk.attn.ones_lambda is not None:
                assert blk.attn.ones_lambda.dtype == torch.float32


def test_standard_rope_scaling_modes_kv_cache_equivalence() -> None:
    """Verify prefill + chunked continuation + T=1 KV-cache decode matches forward() under all 4 YaRN/NTK scaling modes."""
    torch.manual_seed(505)
    cfg_mini = ScaleLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=3, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    seq = torch.randint(5, 120, (2, 32))

    for scale_mode in ("true_dynamic_yarn", "true_dynamic_ntk", "yarn", "dynamic_ntk"):
        m = CausalBPETransformer(cfg_mini, arm="standard_rope").eval()
        m.set_rope_scaling(scale_mode, orig_max_len=16)
        full_logits, _, _ = m(seq, targets=seq)

        cache = m.init_kv_cache(batch_size=2, max_seq_len=32, device="cpu", dtype=torch.float32)
        p1 = m.forward_with_kv_cache(seq[:, :10], cache, return_all_logits=True)
        p2 = m.forward_with_kv_cache(seq[:, 10:16], cache, return_all_logits=True)
        steps = [p1, p2]
        for t in range(16, 32):
            steps.append(m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False))
        cat_logits = torch.cat(steps, dim=1)
        max_diff = (full_logits - cat_logits).abs().max().item()
        assert max_diff < 1e-5, f"KV-cache scaling mismatch on {scale_mode}: {max_diff}"


def test_decisive_closure_bpe_indentation_and_frozen_clock_zero_drift() -> None:
    """Headless verification of GPT-2 BPE merged-space Python indentation stratification & 0.0-drift frozen-clock probe."""
    from modal_decisive_closure import (
        NEW_UNIFIED_ARMS,
        build_bpe_indentation_tables,
        run_frozen_clock_probe_and_long_kv_eval,
        stratify_code_losses_numpy,
    )

    vocab = {
        0: "def",
        1: " solve",
        2: "(items):",
        3: "\n",
        4: " ",
        5: " out",
        6: " = []",
        7: " for",
        8: " x",
        9: " in",
        10: " items:",
        11: " if",
        12: " > 0:",
        13: ".append(x * 2)",
        14: " return",
        15: "<|endoftext|>",
    }

    class _MockGPT2Enc:
        n_vocab = 16
        eot_token = 15

        def decode(self, ids: list[int]) -> str:
            return "".join(vocab[i] for i in ids)

    enc = _MockGPT2Enc()
    seq_ids = (
        [0, 1, 2, 3]
        + [4] * 3
        + [5, 6, 3]
        + [4] * 3
        + [7, 8, 9, 10, 3]
        + [4] * 7
        + [11, 8, 12, 3]
        + [4] * 11
        + [5, 13, 3]
        + [4] * 7
        + [14, 5, 3]
    )
    toks = np.asarray(seq_ids, dtype=np.int64)
    tables = build_bpe_indentation_tables(enc, enc.eot_token)
    xs = toks[:-1].reshape(1, -1)
    ys = toks[1:].reshape(1, -1)
    st = stratify_code_losses_numpy(xs, ys, np.ones_like(xs, dtype=np.float32) * 2.5, tables)
    assert st["ind8_cnt"] == 3 and st["ind12_cnt"] == 1 and st["rep8_cnt"] == 4

    cfg_mini = ScaleLMConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=3, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    rng = np.random.default_rng(42)
    fake_train = rng.integers(5, 180, size=2048, dtype=np.uint16)
    fake_val = rng.integers(5, 180, size=2048, dtype=np.uint16)
    cues = {
        "keys": list(range(180, 192)),
        "vals": list(range(192, 204)),
        "prefix": [210, 211],
        "assign": [212],
        "query": [213, 211],
    }
    for arm in NEW_UNIFIED_ARMS:
        m = CausalBPETransformer(cfg_mini, arm=arm)
        _, res = run_frozen_clock_probe_and_long_kv_eval(
            unprobed_model=m,
            train_tokens=fake_train,
            val_tokens=fake_val,
            cue_bundle=cues,
            probe_steps=2,
            seq_len=160,
            micro_batch_size=4,
            eval_seq_lengths=(160, 320),
            n_eval_kv=8,
            device="cpu",
        )
        assert res["frozen_clock_params"] > 0
        assert 0.0 <= res["T320_prose_untouched_acc"] <= 1.0


def test_rolesplit_124m_arms_vault_floor_and_kv_cache_equivalence() -> None:
    """Verify v21_rolesplit_dekker_60_4 and split_ema2_rolesplit_60_4 hard-zero vault floor & KV-cache parity."""
    from modal_rolesplit_closure import ROLESPLIT_ARMS

    cfg_mini = ScaleLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=4, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    seq = torch.randint(5, 110, (2, 24))
    for arm in ROLESPLIT_ARMS:
        m = CausalBPETransformer(cfg_mini, arm=arm).eval()
        eps0 = m.blocks[0].attn.ema_gate.get_epsilons()
        assert eps0 is not None and eps0[0].item() == 0.0 and abs(eps0[-1].item() - 0.85) < 1e-3
        with torch.no_grad():
            full_logits, _, _ = m(seq, targets=seq)
            cache = m.init_kv_cache(2, 24, device="cpu", dtype=torch.float32)
            pref = m.forward_with_kv_cache(seq[:, :10], cache, return_all_logits=True)
            steps = [pref] + [m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False) for t in range(10, 24)]
            assert (full_logits - torch.cat(steps, dim=1)).abs().max().item() < 2e-5


def test_irope_3to1_and_124m_vault_mscale_kv_equivalence() -> None:
    """Verify 3:1 RoPE:NoPE interleaving, 0.0% param spread, and 124M vault_mscale / nope_mscale KV-cache parity."""
    cfg_124m = ScaleLMConfig()
    with torch.device("meta"):
        p_std = CausalBPETransformer(cfg_124m, arm="standard_rope").count_parameters()
        m_irope = CausalBPETransformer(cfg_124m, arm="irope_3to1")
        assert m_irope.count_parameters() == p_std
        assert m_irope.d_ff == cfg_124m.base_d_ff
        nope_layers = [li for li, blk in enumerate(m_irope.blocks) if blk.attn.arm == "standard_nope"]
        assert nope_layers == [3, 7, 11], f"Expected 3:1 NoPE layers [3, 7, 11], got {nope_layers}"

    torch.manual_seed(707)
    cfg_mini = ScaleLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=4, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    seq = torch.randint(5, 110, (2, 28))

    # 1. irope_3to1 raw & with Llama-4 nope_mscale
    m_ir = CausalBPETransformer(cfg_mini, arm="irope_3to1").eval()
    with torch.no_grad():
        base_lg, _, _ = m_ir(seq, targets=seq)
        cache = m_ir.init_kv_cache(2, 28, device="cpu", dtype=torch.float32)
        p1 = m_ir.forward_with_kv_cache(seq[:, :12], cache, return_all_logits=True)
        steps = [p1] + [m_ir.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False) for t in range(12, 28)]
        assert (base_lg - torch.cat(steps, dim=1)).abs().max().item() < 1e-5

        m_ir.set_nope_mscale(True, orig_max_len=12, beta=0.1)
        scaled_lg, _, _ = m_ir(seq, targets=seq)
        assert (scaled_lg[:, :12] - base_lg[:, :12]).abs().max().item() < 1e-6
        assert (scaled_lg[:, 12:] - base_lg[:, 12:]).abs().max().item() > 1e-4
        cache2 = m_ir.init_kv_cache(2, 28, device="cpu", dtype=torch.float32)
        p2 = m_ir.forward_with_kv_cache(seq[:, :12], cache2, return_all_logits=True)
        steps2 = [p2] + [m_ir.forward_with_kv_cache(seq[:, t : t + 1], cache2, return_all_logits=False) for t in range(12, 28)]
        assert (scaled_lg - torch.cat(steps2, dim=1)).abs().max().item() < 1e-5

    # 2. split_ema2_rolesplit_60_4 causal vault_mscale (leaves <=orig_max_len unchanged and matches KV-cache)
    m_rs = CausalBPETransformer(cfg_mini, arm="split_ema2_rolesplit_60_4").eval()
    with torch.no_grad():
        rs_base, _, _ = m_rs(seq, targets=seq)
        m_rs.set_vault_mscale(True, orig_max_len=12, coeff=0.1)
        rs_scaled, _, _ = m_rs(seq, targets=seq)
        assert (rs_scaled[:, :12] - rs_base[:, :12]).abs().max().item() < 1e-6
        assert (rs_scaled[:, 12:] - rs_base[:, 12:]).abs().max().item() > 1e-4
        cache3 = m_rs.init_kv_cache(2, 28, device="cpu", dtype=torch.float32)
        p3 = m_rs.forward_with_kv_cache(seq[:, :12], cache3, return_all_logits=True)
        steps3 = [p3] + [m_rs.forward_with_kv_cache(seq[:, t : t + 1], cache3, return_all_logits=False) for t in range(12, 28)]
        assert (rs_scaled - torch.cat(steps3, dim=1)).abs().max().item() < 2e-5
        m_rs.set_vault_mscale(False)
        rs_restored, _, _ = m_rs(seq, targets=seq)
        assert torch.equal(rs_base, rs_restored)

    with pytest.raises(ValueError, match="orig_max_len"):
        m_ir.set_nope_mscale(True, orig_max_len=0)
    with pytest.raises(ValueError, match="orig_max_len"):
        m_rs.set_vault_mscale(True, orig_max_len=-4)

    # B=1, T=1, H=1 fox_dekker_scalar must not trigger custom_op input-aliasing RuntimeError
    cfg_h1 = ScaleLMConfig(vocab_size=128, d_model=64, n_heads=1, n_layers=1, base_d_ff=128)
    m_fox_h1 = CausalBPETransformer(cfg_h1, arm="fox_dekker_scalar").eval()
    tok1 = torch.randint(5, 100, (1, 1))
    with torch.no_grad():
        lg_h1, _, _ = m_fox_h1(tok1, targets=tok1)
        assert torch.isfinite(lg_h1).all()


def test_bf16_tc_chunked_ema_scan_precision_and_grad() -> None:
    """Verify H100 bf16-TC two-level chunked EMA scan matches exact fp32 chunked scan (fwd + bwd)."""
    from bpe_124m import _chunked_ema_prev_scan_bf16_tc

    torch.manual_seed(20261228)
    for T in (129, 257, 513):
        u_ref = torch.randn(2, 4, T, 32, dtype=torch.float32, requires_grad=True)
        g_ref = torch.tensor([0.20, 0.55, 0.85, 0.94], dtype=torch.float32, requires_grad=True)
        s_ref, last_ref = chunked_ema_prev_scan(u_ref, g_ref, chunk_size=128)
        w_s = torch.randn_like(s_ref)
        w_l = torch.randn_like(last_ref)
        ((s_ref * w_s).sum() + (last_ref * w_l).sum()).backward()

        u_bf = u_ref.detach().clone().requires_grad_(True)
        g_bf = g_ref.detach().clone().requires_grad_(True)
        s_bf, last_bf = _chunked_ema_prev_scan_bf16_tc(u_bf, g_bf, chunk_size=128)
        ((s_bf * w_s).sum() + (last_bf * w_l).sum()).backward()

        for name, a, b in (
            ("s_prev", s_bf, s_ref),
            ("last_state", last_bf, last_ref),
            ("grad_u", u_bf.grad, u_ref.grad),
            ("grad_gamma", g_bf.grad, g_ref.grad),
        ):
            assert torch.isfinite(a).all(), f"Non-finite {name} at T={T}"
            rel_l2 = (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12)
            assert rel_l2 < 0.015, f"bf16-TC EMA {name} drift too large at T={T}: rel_l2={rel_l2:.5f}"


def test_v064_static_hetero_and_rolesplit_qk_arms() -> None:
    """Verify B2 (`static_hetero_dekker_60_4`), B3-min (`split_ema2_rolesplit_qk_60_4`), and QK-only Dekker autograd."""
    from bpe_124m import _fused_qkv_dekker_60_4_qk_fwd_op

    # 1. Exact fp64 gradcheck for _fused_qkv_dekker_60_4_qk_fwd_op (Q/K rotated, V unrotated)
    torch.manual_seed(20261229)
    qkv_64 = torch.randn(1, 5, 2, 3 * 16 - 8, dtype=torch.float64, requires_grad=True)
    clk_64 = torch.cumsum(torch.rand(1, 2, 5, dtype=torch.float64) * 0.4 + 0.1, dim=-1).detach().requires_grad_(True)
    lam_64 = torch.tensor([0.02, 0.06], dtype=torch.float64, requires_grad=True)
    inv_f16 = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float64) / 16.0))
    assert torch.autograd.gradcheck(
        lambda qkv, c, l: _fused_qkv_dekker_60_4_qk_fwd_op(qkv, c, l, inv_f16),
        (qkv_64, clk_64, lam_64),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
    # Verify V output is unrotated (identical to raw V slice of qkv_184)
    _, _, v_out = _fused_qkv_dekker_60_4_qk_fwd_op(qkv_64, clk_64, lam_64, inv_f16)
    v_raw = qkv_64[:, :, :, 24:].transpose(1, 2)
    assert torch.allclose(v_out, v_raw, atol=1e-12)

    # 2. Parameter parity & alignment at 124M scale on meta device
    cfg_124m = ScaleLMConfig()
    with torch.device("meta"):
        p_std = CausalBPETransformer(cfg_124m, arm="standard_rope").count_parameters()
        m_rs = CausalBPETransformer(cfg_124m, arm="split_ema2_rolesplit_60_4")
        m_qk = CausalBPETransformer(cfg_124m, arm="split_ema2_rolesplit_qk_60_4")
        m_st = CausalBPETransformer(cfg_124m, arm="static_hetero_dekker_60_4")
        assert m_qk.count_parameters() == m_rs.count_parameters()
        assert m_qk.d_ff == m_rs.d_ff
        assert m_st.d_ff % 16 == 0
        assert abs(m_st.count_parameters() - p_std) / p_std < 1e-5

    # 3. KV-cache equivalence, fp32 buffer preservation, backward grads, & vault_mscale on mini models
    cfg_mini = ScaleLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=4, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    seq = torch.randint(5, 110, (2, 24))

    # B2: static_hetero_dekker_60_4
    m_b2 = CausalBPETransformer(cfg_mini, arm="static_hetero_dekker_60_4")
    rates = [[0.03, 0.25, 0.55, 0.92] for _ in range(4)]
    m_b2.set_static_clock_rates(rates)
    lg, loss, diag = m_b2(seq, targets=seq, return_diagnostics=True)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert m_b2.blocks[0].attn.spiral_eta.grad is not None
    assert diag is not None and torch.allclose(diag[0]["g"][0, :, 0], torch.tensor(rates[0]))
    m_b2.eval()
    with torch.no_grad():
        full_lg, _, _ = m_b2(seq, targets=seq)
        cache = m_b2.init_kv_cache(2, 24, device="cpu", dtype=torch.float32)
        p1 = m_b2.forward_with_kv_cache(seq[:, :9], cache, return_all_logits=True)
        p2 = m_b2.forward_with_kv_cache(seq[:, 9:15], cache, return_all_logits=True)
        steps = [p1, p2] + [m_b2.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False) for t in range(15, 24)]
        assert (full_lg - torch.cat(steps, dim=1)).abs().max().item() < 2e-5
    m_b2_bf = CausalBPETransformer(cfg_mini, arm="static_hetero_dekker_60_4")
    m_b2_bf.set_static_clock_rates(rates)
    m_b2_bf = m_b2_bf.bfloat16()
    assert m_b2_bf.blocks[0].attn.static_rates.dtype == torch.float32

    # B3-min: split_ema2_rolesplit_qk_60_4
    m_b3 = CausalBPETransformer(cfg_mini, arm="split_ema2_rolesplit_qk_60_4")
    eps0 = m_b3.blocks[0].attn.ema_gate.get_epsilons()
    assert eps0 is not None and eps0[0].item() == 0.0 and abs(eps0[-1].item() - 0.85) < 1e-3
    lg3, loss3, _ = m_b3(seq, targets=seq)
    assert loss3 is not None and torch.isfinite(loss3)
    loss3.backward()
    assert m_b3.blocks[0].attn.ema_gate.u_proj.weight.grad is not None
    assert m_b3.blocks[2].attn.unary_gate.weight.grad is not None
    m_b3.eval()
    with torch.no_grad():
        full_lg3, _, _ = m_b3(seq, targets=seq)
        cache3 = m_b3.init_kv_cache(2, 24, device="cpu", dtype=torch.float32)
        pref3 = m_b3.forward_with_kv_cache(seq[:, :10], cache3, return_all_logits=True)
        steps3 = [pref3] + [m_b3.forward_with_kv_cache(seq[:, t : t + 1], cache3, return_all_logits=False) for t in range(10, 24)]
        assert (full_lg3 - torch.cat(steps3, dim=1)).abs().max().item() < 2e-5


def test_v066_static_hetero_qk_and_virtual_sink_arms() -> None:
    """Verify C2 (`static_hetero_dekker_qk_60_4`) and C3 (`split_ema2_rolesplit_qk_sink_60_4`) math, parity, & KV cache."""
    import math
    from bpe_124m import _fused_qkv_dekker_60_4_qk_fwd_op

    # 1. Parameter parity at 124M scale on meta device
    cfg_124m = ScaleLMConfig()
    with torch.device("meta"):
        p_std = CausalBPETransformer(cfg_124m, arm="standard_rope").count_parameters()
        m_c2 = CausalBPETransformer(cfg_124m, arm="static_hetero_dekker_qk_60_4")
        m_c3 = CausalBPETransformer(cfg_124m, arm="split_ema2_rolesplit_qk_sink_60_4")
        assert m_c2.d_ff == 3120 and m_c2.d_ff % 16 == 0
        assert abs(m_c2.count_parameters() - p_std) / p_std < 1e-5
        assert abs(m_c3.count_parameters() - p_std) / p_std < 2e-4

    # 2. Causality, zero dead params, and KV-cache equivalence for both arms
    torch.manual_seed(2026066)
    cfg_mini = ScaleLMConfig(vocab_size=128, d_model=128, n_heads=4, n_layers=3, base_d_ff=256, d_gate_ema=16, d_gate_gram=4)
    seq = torch.randint(5, 110, (2, 23))
    for arm in ("static_hetero_dekker_qk_60_4", "split_ema2_rolesplit_qk_sink_60_4"):
        m = CausalBPETransformer(cfg_mini, arm=arm)
        if arm == "static_hetero_dekker_qk_60_4":
            m.set_static_clock_rates([[0.03, 0.25, 0.55, 0.92] for _ in range(3)])
        _, loss, _ = m(seq, targets=seq)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        dead = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().max().item() == 0.0)]
        assert not dead, f"Dead trainable params in {arm}: {dead}"
        m.eval()
        with torch.no_grad():
            seq2 = seq.clone()
            seq2[:, 11:] = torch.randint(5, 110, (2, 12))
            lg1, _, _ = m(seq, targets=seq)
            lg2, _, _ = m(seq2, targets=seq2)
            assert (lg1[:, :11] - lg2[:, :11]).abs().max().item() < 1e-6
            cache = m.init_kv_cache(2, 28, device="cpu", dtype=torch.float32)
            p1 = m.forward_with_kv_cache(seq[:, :9], cache, return_all_logits=True)
            p2 = m.forward_with_kv_cache(seq[:, 9:15], cache, return_all_logits=True)
            steps = [p1, p2] + [m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False) for t in range(15, 23)]
            assert (lg1 - torch.cat(steps, dim=1)).abs().max().item() < 2e-5

    # 3. Exact mathematical identity of 14-bit Dekker virtual sink vs. explicit softmax1
    m_sink = CausalBPETransformer(cfg_mini, arm="split_ema2_rolesplit_qk_sink_60_4").eval()
    attn = m_sink.blocks[0].attn
    with torch.no_grad():
        attn.sink_logit.copy_(torch.tensor([1.75, -0.8, 3.2, 0.4]))
        x = torch.randn(2, 17, 128)
        out_fa, _ = attn(x)
        qkv_184 = attn.qkv(x).view(2, 17, 4, 3 * 32 - 8)
        g, _, _ = attn.ema_gate(x)
        clock = torch.cumsum(g, dim=-1)
        lam = F.softplus(attn.spiral_eta.float())
        q64, k64, v64 = _fused_qkv_dekker_60_4_qk_fwd_op(qkv_184, clock, lam, attn.inv_freq)
        scores = torch.matmul(q64, k64.transpose(-2, -1)) / math.sqrt(32)
        scores = scores.masked_fill(torch.triu(torch.ones(17, 17, dtype=torch.bool), diagonal=1), float("-inf"))
        scores_ext = torch.cat([attn.sink_logit.float().view(1, 4, 1, 1).expand(2, 4, 17, 1), scores], dim=-1)
        out_ref = torch.matmul(torch.softmax(scores_ext, dim=-1), torch.cat([torch.zeros(2, 4, 1, 32), v64], dim=2))
        rho = torch.sigmoid(attn.consult_gate(x).float()).transpose(1, 2)
        out_ref = attn.o_proj((out_ref * rho.unsqueeze(-1)).transpose(1, 2).contiguous().view(2, 17, 128))
        assert (out_fa - out_ref).abs().max().item() < 2e-5








