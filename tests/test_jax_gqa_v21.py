"""Cross-framework parity tests between PyTorch `HelicalStateGatedGQA` and JAX/TPU `jax_gqa_v21`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from state_gated_rope.gqa_v21 import HelicalStateGatedGQA, chunked_gqa_ema_prev_scan
from state_gated_rope.jax_gqa_v21 import (
    JaxHelicalGQAConfig,
    init_jax_helical_gqa_params,
    init_jax_helical_kv_cache,
    jax_associative_ema_prev_scan,
    jax_chunked_mxu_ema_prev_scan,
    jax_helical_gqa_decode_step,
    jax_helical_gqa_forward,
    jax_helical_gqa_kv_step,
    pytorch_helical_gqa_to_jax_params,
)


def test_jax_associative_vs_mxu_chunked_vs_pytorch_ema_scan_parity() -> None:
    rng = np.random.default_rng(12)
    u_np = rng.standard_normal((2, 4, 300, 32)).astype(np.float32)
    u_np /= np.linalg.norm(u_np, axis=-1, keepdims=True)
    g_np = np.array([0.92, 0.78, 0.50, 0.22], dtype=np.float32)

    s_pt, last_pt = chunked_gqa_ema_prev_scan(torch.from_numpy(u_np), torch.from_numpy(g_np), use_bf16_tc=False)
    s_assoc, last_assoc = jax_associative_ema_prev_scan(jnp.asarray(u_np), jnp.asarray(g_np))
    s_mxu, last_mxu = jax_chunked_mxu_ema_prev_scan(jnp.asarray(u_np), jnp.asarray(g_np), use_bf16_mxu=False)

    assert np.max(np.abs(np.asarray(s_assoc) - np.asarray(s_mxu))) < 2e-6
    assert np.max(np.abs(np.asarray(s_mxu) - s_pt.numpy())) < 2e-6
    assert np.max(np.abs(np.asarray(last_assoc) - last_pt.numpy())) < 2e-6
    assert np.max(np.abs(np.asarray(last_mxu) - last_pt.numpy())) < 2e-6


@pytest.mark.parametrize("clock_mode", ["ema", "linear", "fox"])
def test_jax_vs_pytorch_forward_kv_decode_and_backward_grad_parity(clock_mode: str) -> None:
    torch.manual_seed(2026)
    pt_attn = HelicalStateGatedGQA(
        d_model=512,
        n_heads=4,
        n_kv_heads=2,
        d_gate=16,
        rope_base=10_000.0,
        clock_mode=clock_mode,
        split_bf16=True,
    ).float()

    cfg, jax_params = pytorch_helical_gqa_to_jax_params(pt_attn)

    rng = np.random.default_rng(77)
    x_np = (rng.standard_normal((2, 24, 512)) * 0.25).astype(np.float32)
    dy_np = (rng.standard_normal((2, 24, 512)) * 0.1).astype(np.float32)

    # 1. Forward + Backward parameter & input gradient equivalence in fp32
    x_pt = torch.tensor(x_np, requires_grad=True)
    y_pt, diag_pt = pt_attn(x_pt, return_diagnostics=True)
    loss_pt = (y_pt * torch.from_numpy(dy_np)).sum()
    loss_pt.backward()

    def _jax_loss_fn(p: dict[str, jax.Array], x_in: jax.Array) -> jax.Array:
        y_j, _ = jax_helical_gqa_forward(cfg, p, x_in, return_diagnostics=False)
        return jnp.sum(y_j * jnp.asarray(dy_np))

    y_jax, diag_jax = jax_helical_gqa_forward(cfg, jax_params, jnp.asarray(x_np), return_diagnostics=True)
    grads_p, grad_x = jax.grad(_jax_loss_fn, argnums=(0, 1))(jax_params, jnp.asarray(x_np))

    assert np.max(np.abs(np.asarray(y_jax) - y_pt.detach().numpy())) < 1e-5
    assert diag_pt is not None and diag_jax is not None
    assert np.max(np.abs(np.asarray(diag_jax["clock"]) - diag_pt["clock"].numpy())) < 1e-5
    assert np.max(np.abs(np.asarray(grad_x) - x_pt.grad.numpy())) < 1.5e-5
    assert np.max(np.abs(np.asarray(grads_p["w_qkvu"]) - pt_attn.qkvu.weight.grad.numpy().T)) < 1.5e-5
    assert np.max(np.abs(np.asarray(grads_p["w_o"]) - pt_attn.o_proj.weight.grad.numpy().T)) < 1.5e-5

    for pname in ("gamma_logit", "alpha", "eps_logit", "gate_bias", "spiral_eta"):
        if pname in grads_p:
            pt_p = getattr(pt_attn, pname)
            assert pt_p is not None and pt_p.grad is not None
            assert np.max(np.abs(np.asarray(grads_p[pname]) - pt_p.grad.numpy())) < 1.5e-5, f"{pname} grad mismatch"

    # 2. Also verify associative-scan backend produces identical output on EMA
    if clock_mode == "ema":
        cfg_assoc = JaxHelicalGQAConfig(**{**cfg.__dict__, "scan_backend": "associative"})
        y_assoc, _ = jax_helical_gqa_forward(cfg_assoc, jax_params, jnp.asarray(x_np))
        assert np.max(np.abs(np.asarray(y_assoc) - np.asarray(y_jax))) < 1e-5

    # 3. Verify single-compile static-shape JIT T=1 decode (0 XLA recompiles + NaN-poisoned unwritten cache immunity)
    cache = init_jax_helical_kv_cache(cfg, batch_size=2, max_seq_len=24, dtype=jnp.float32)
    cache["k"] = jnp.full_like(cache["k"], jnp.nan)
    cache["v"] = jnp.full_like(cache["v"], jnp.nan)
    x_j = jnp.asarray(x_np)
    y_pref1, cache = jax_helical_gqa_kv_step(cfg, jax_params, x_j[:, :6, :], cache, start_pos=0)
    y_pref2, cache = jax_helical_gqa_kv_step(cfg, jax_params, x_j[:, 6:10, :], cache, start_pos=6)
    jit_step = jax.jit(lambda p, xt, c, sp: jax_helical_gqa_decode_step(cfg, p, xt, c, sp))
    outs = [y_pref1, y_pref2]
    for t in range(10, 24):
        yt, cache = jit_step(jax_params, x_j[:, t : t + 1, :], cache, jnp.int32(t))
        outs.append(yt)
    assert jit_step._cache_size() == 1, f"Expected 1 XLA compile across all decode positions, got {jit_step._cache_size()}"
    y_cat = jnp.concatenate(outs, axis=1)
    assert np.all(np.isfinite(np.asarray(y_cat)))
    assert np.max(np.abs(np.asarray(y_cat) - np.asarray(y_jax))) < 1e-5


def test_jax_bf16_dekker_124_4_parity_and_fp16_guard() -> None:
    torch.manual_seed(91)
    pt_attn = HelicalStateGatedGQA(d_model=512, n_heads=4, n_kv_heads=2, d_gate=16, split_bf16=True).bfloat16()
    cfg, jax_params = pytorch_helical_gqa_to_jax_params(pt_attn)
    jax_params_bf16 = {
        k: (v.astype(jnp.bfloat16) if k in ("w_qkvu", "w_o") else v) for k, v in jax_params.items()
    }

    x_pt = (torch.randn(1, 16, 512) * 0.25).bfloat16().detach().requires_grad_(True)
    dy_pt = (torch.randn(1, 16, 512) * 0.1).bfloat16()
    y_pt, _ = pt_attn(x_pt)
    (y_pt * dy_pt).float().sum().backward()

    x_jax = jnp.asarray(x_pt.detach().float().numpy()).astype(jnp.bfloat16)
    dy_jax = jnp.asarray(dy_pt.float().numpy()).astype(jnp.bfloat16)
    y_jax, _ = jax_helical_gqa_forward(cfg, jax_params_bf16, x_jax)
    assert np.max(np.abs(np.asarray(y_jax.astype(jnp.float32)) - y_pt.detach().float().numpy())) < 5e-2

    grads_p, grad_x = jax.grad(
        lambda p, xi: jnp.sum(jax_helical_gqa_forward(cfg, p, xi)[0].astype(jnp.float32) * dy_jax.astype(jnp.float32)),
        argnums=(0, 1),
    )(jax_params_bf16, x_jax)
    assert np.max(np.abs(np.asarray(grad_x.astype(jnp.float32)) - x_pt.grad.float().numpy())) < 2e-2
    assert np.max(np.abs(np.asarray(grads_p["spiral_eta"]) - pt_attn.spiral_eta.grad.float().numpy())) < 5e-3

    with pytest.raises(ValueError, match="bf16 or fp32"):
        jax_helical_gqa_forward(cfg, jax_params, jnp.zeros((1, 4, 512), dtype=jnp.float16))


def test_jax_multi_vault_linear_clock_bias_matches_pytorch() -> None:
    pt_attn = HelicalStateGatedGQA(
        d_model=512,
        n_heads=4,
        n_kv_heads=4,
        d_gate=16,
        clock_mode="linear",
        n_zero_floor_groups=2,
    )
    j_cfg = JaxHelicalGQAConfig(
        d_model=512,
        n_heads=4,
        n_kv_heads=4,
        d_gate=16,
        clock_mode="linear",
        n_zero_floor_groups=2,
    )
    j_params = init_jax_helical_gqa_params(j_cfg, jax.random.PRNGKey(0))
    expected = np.array([-4.5, -3.5, -1.5, 2.0], dtype=np.float32)
    assert np.allclose(pt_attn.gate_bias.detach().numpy(), expected, atol=1e-6)
    assert np.allclose(np.asarray(j_params["gate_bias"]), expected, atol=1e-6)

    with pytest.raises(ValueError, match="n_zero_floor_groups"):
        JaxHelicalGQAConfig(d_model=512, n_heads=4, n_kv_heads=2, clock_mode="linear", n_zero_floor_groups=-1)
    with pytest.raises(ValueError, match="n_zero_floor_groups"):
        JaxHelicalGQAConfig(d_model=512, n_heads=4, n_kv_heads=2, clock_mode="ema", n_zero_floor_groups=3)

