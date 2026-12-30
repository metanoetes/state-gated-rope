"""Unit tests for Phase 3a Scout arms (Proposition-2 floored role-split & Selective RoPE + FoX)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from bpe_124m import CausalBPETransformer, ScaleAttentionArm, ScaleLMConfig


SCOUT_NEW_ARMS = (
    "split_ema2_rolesplit_qk_p2floor_60_4",
    "split_ema2_rolesplit_qk_p2floor_2v_60_4",
    "selective_rope_fox_dekker_60_4",
)


def test_phase3a_124m_parameter_parity() -> None:
    with torch.device("meta"):
        cfg = ScaleLMConfig()
        p_std = CausalBPETransformer(cfg, arm="standard_rope").count_parameters()
        for arm in SCOUT_NEW_ARMS:
            m = CausalBPETransformer(cfg, arm=arm)
            p = m.count_parameters()
            spread = abs(p - p_std) / p_std
            assert m.d_ff % 2 == 0, f"{arm}: odd d_ff={m.d_ff}"
            assert spread < 2e-4, f"{arm}: spread={spread:.6e} >= 2e-4 (params={p:,}, std={p_std:,})"


def test_p2floor_structural_lower_bounds_all_layers() -> None:
    """Even under adversarial -100 logits, non-vault heads strictly hold eps >= 0.15 and lam >= 0.012 on L0..L5."""
    cfg = ScaleLMConfig(vocab_size=128, d_model=192, n_heads=12, n_layers=6, base_d_ff=256, d_gate_ema=8)
    x = torch.randn(2, 32, 192)
    for arm, exp_vaults in (
        ("split_ema2_rolesplit_qk_p2floor_60_4", 3),
        ("split_ema2_rolesplit_qk_p2floor_2v_60_4", 2),
    ):
        m = CausalBPETransformer(cfg, arm=arm).eval()
        with torch.no_grad():
            for blk in m.blocks:
                blk.attn.spiral_eta.fill_(-100.0)
                if hasattr(blk.attn, "ema_gate"):
                    blk.attn.ema_gate.eps_logit.fill_(-100.0)
                    blk.attn.ema_gate.alpha.fill_(-100.0)
                else:
                    blk.attn.unary_eps_logit.fill_(-100.0)
                    blk.attn.unary_gate.bias.fill_(-100.0)
                    blk.attn.unary_gate.weight.zero_()

            for li, blk in enumerate(m.blocks):
                attn = blk.attn
                assert attn.n_vault_heads == exp_vaults
                lams = attn.get_dekker_lambdas()
                assert (lams[:exp_vaults] < 1e-6).all(), f"{arm} L{li} vault lambda unexpectedly floored"
                assert (lams[exp_vaults:] >= 0.012 - 1e-6).all(), f"{arm} L{li} non-vault lambda below 0.012: {lams}"

                eps = attn.ema_gate.get_epsilons() if hasattr(attn, "ema_gate") else attn.get_unary_epsilons()
                assert eps is not None
                assert (eps[:exp_vaults] == 0.0).all(), f"{arm} L{li} vault eps != 0"
                assert (eps[exp_vaults:] >= 0.15 - 1e-6).all(), f"{arm} L{li} non-vault eps below 0.15: {eps}"

                _, diag = attn(x, return_diagnostics=True)
                assert diag is not None
                g = diag["g"]  # (B, H, T)
                assert float(g[:, exp_vaults:, :].min().item()) >= 0.15 - 1e-5, f"{arm} L{li} min g < 0.15"
                # Worst-case Prop-2 rate >= 0.012 * 0.15 = 0.0018/tok
                min_rate = float((lams[exp_vaults:].view(1, -1, 1) * g[:, exp_vaults:, :]).min().item())
                assert min_rate >= 0.0018 - 1e-6, f"{arm} L{li} Prop-2 rate {min_rate:.6f} < 0.0018"


def test_phase3a_bf16_buffer_precision_preserved() -> None:
    cfg = ScaleLMConfig(vocab_size=128, d_model=192, n_heads=12, n_layers=4, base_d_ff=256, d_gate_ema=8)
    for arm in SCOUT_NEW_ARMS:
        m = CausalBPETransformer(cfg, arm=arm).bfloat16()
        for blk in m.blocks:
            attn = blk.attn
            assert attn.inv_freq.dtype == torch.float32
            if hasattr(attn, "min_lambda"):
                assert attn.min_lambda.dtype == torch.float32
            if hasattr(attn, "unary_min_eps_nv"):
                assert attn.unary_min_eps_nv.dtype == torch.float32
            if hasattr(attn, "ema_gate") and attn.ema_gate.min_eps_nonvault is not None:
                assert attn.ema_gate.min_eps_nonvault.dtype == torch.float32
            if hasattr(attn, "ones_lambda"):
                assert attn.ones_lambda.dtype == torch.float32


def test_phase3a_kv_cache_and_eval_prep_parity() -> None:
    torch.manual_seed(2026)
    seq = torch.randint(4, 120, (2, 19))
    cfg = ScaleLMConfig(vocab_size=128, d_model=192, n_heads=12, n_layers=4, base_d_ff=256, d_gate_ema=8)
    for arm in SCOUT_NEW_ARMS:
        torch.manual_seed(77)
        m = CausalBPETransformer(cfg, arm=arm).eval()
        with torch.no_grad():
            full_lg, _, _ = m(seq, targets=seq)
            cache = m.init_kv_cache(2, 24, device="cpu", dtype=torch.float32)
            p_lg = m.forward_with_kv_cache(seq[:, :11], cache, return_all_logits=True)
            steps = [p_lg]
            for t in range(11, 19):
                steps.append(m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False))
            cat_lg = torch.cat(steps, dim=1)
            kv_err = float((full_lg - cat_lg).abs().max().item())
            assert kv_err < 1e-5, f"{arm}: KV cache parity err={kv_err:.3e}"

            # Check prepare_dekker_qkv_for_eval matches block forward exactly
            x_h = m.tok_emb(seq)
            for li, blk in enumerate(m.blocks):
                xn = blk.norm1(x_h)
                ref_out, _ = blk.attn(xn)
                q, k, v, _, v_rot_on, _, _ = blk.attn.prepare_dekker_qkv_for_eval(xn)
                assert not v_rot_on
                a_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                eval_out = blk.attn.o_proj(a_out.transpose(1, 2).contiguous().view_as(xn))
                prep_err = float((ref_out - eval_out).abs().max().item())
                assert prep_err < 1e-5, f"{arm} L{li}: prepare_dekker_qkv_for_eval err={prep_err:.3e}"
                x_h = x_h + ref_out
                x_h = x_h + blk.fc2(F.gelu(blk.fc1(blk.norm2(x_h)), approximate="tanh"))


def test_phase3a_gradients_flow_to_all_new_parameters() -> None:
    torch.manual_seed(101)
    seq = torch.randint(4, 120, (2, 16))
    cfg = ScaleLMConfig(vocab_size=128, d_model=192, n_heads=12, n_layers=4, base_d_ff=256, d_gate_ema=8)
    for arm in SCOUT_NEW_ARMS:
        m = CausalBPETransformer(cfg, arm=arm).train()
        _, loss, _ = m(seq, targets=seq)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None, f"{arm}: missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"{arm}: non-finite grad on {name}"
            assert float(p.grad.abs().sum().item()) > 0.0, f"{arm}: zero grad on {name}"
