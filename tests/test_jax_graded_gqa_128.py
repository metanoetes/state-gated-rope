"""CPU Parity & Causality Verification Suite for Pure-JAX Non-Abelian `SO(3)⊕1` GQA (`jax_graded_gqa_128.py`)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

# Optional cross-repo PyTorch parity checks use `gauge-rope` when installed,
# passed via `GAUGE_ROPE_ROOT`, or present as an adjacent sibling checkout.
_env_gauge_root = os.environ.get("GAUGE_ROPE_ROOT")
_sibling_gauge_root = Path(__file__).resolve().parents[2] / "gauge-rope"
for _candidate in (Path(_env_gauge_root) if _env_gauge_root else None, _sibling_gauge_root):
    if _candidate is not None and _candidate.exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
        break

from state_gated_rope.jax_graded_gqa_128 import (
    JaxGradedGQA128Config,
    init_jax_graded_gqa128_params,
    init_jax_graded_kv_cache,
    jax_fast_cayley_quat_scan,
    jax_graded_gqa128_decode_step,
    jax_graded_gqa128_forward,
    jax_graded_gqa128_kv_step,
    jax_quat_cayley2,
    jax_quat_mul,
    pytorch_graded_gqa128_to_jax_params,
)


def test_jax_quat_cayley2_noncommutative_and_unit_norm() -> None:
    wx = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    wy = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32)
    ux = jax_quat_cayley2(wx)
    uy = jax_quat_cayley2(wy)
    assert abs(float(jnp.linalg.norm(ux)) - 1.0) < 1e-6
    assert abs(float(jnp.linalg.norm(uy)) - 1.0) < 1e-6
    comm_diff = float(jnp.max(jnp.abs(jax_quat_mul(ux, uy) - jax_quat_mul(uy, ux))))
    assert comm_diff > 0.5, f"Expected strong non-commutativity, got {comm_diff}"


def test_jax_quat_scan_long_horizon_unit_norm() -> None:
    rng = np.random.default_rng(7)
    omega_long = jnp.asarray(rng.normal(0.0, 0.5, size=(1, 1, 4, 2048, 3)).astype(np.float32))
    g_long = jax_fast_cayley_quat_scan(omega_long)
    norm_err = float(jnp.max(jnp.abs(jnp.linalg.norm(g_long, axis=-1) - 1.0)))
    assert norm_err < 1e-5, f"Long-horizon unit norm drift: {norm_err}"


def test_jax_quat_scan_pytorch_grad_parity() -> None:
    graded_124m = pytest.importorskip(
        "gauge_rope.graded_124m",
        reason="Optional cross-repo PyTorch parity check requires sibling/installed `gauge-rope` (set GAUGE_ROPE_ROOT).",
    )
    fast_cayley_quat_scan = graded_124m.fast_cayley_quat_scan

    rng = np.random.default_rng(7)
    omega_np = rng.normal(0.0, 0.6, size=(2, 1, 31, 64, 3)).astype(np.float32)

    # PyTorch reference fwd + bwd
    omega_pt = torch.tensor(omega_np, requires_grad=True)
    g_pt = fast_cayley_quat_scan(omega_pt)
    w_loss = torch.tensor(rng.normal(0.0, 1.0, size=g_pt.shape).astype(np.float32))
    (g_pt * w_loss).sum().backward()

    # JAX fwd + custom_vjp bwd
    w_loss_j = jnp.asarray(w_loss.numpy())

    def _loss(om: jax.Array) -> jax.Array:
        return jnp.sum(jax_fast_cayley_quat_scan(om) * w_loss_j)

    g_jax = jax_fast_cayley_quat_scan(jnp.asarray(omega_np))
    grad_jax = jax.grad(_loss)(jnp.asarray(omega_np))

    fwd_err = float(np.max(np.abs(np.asarray(g_jax) - g_pt.detach().numpy())))
    bwd_err = float(np.max(np.abs(np.asarray(grad_jax) - omega_pt.grad.numpy())))
    assert fwd_err < 2e-6, f"Scan forward mismatch: {fwd_err}"
    assert bwd_err < 1e-5, f"Scan backward mismatch: {bwd_err}"


@pytest.mark.parametrize("d_model,n_heads,n_kv_heads", [(512, 4, 4), (1024, 8, 4)])
def test_pytorch_to_jax_graded_gqa128_fwd_and_grad_parity(d_model: int, n_heads: int, n_kv_heads: int) -> None:
    graded_gqa_128 = pytest.importorskip(
        "gauge_rope.graded_gqa_128",
        reason="Optional cross-repo PyTorch parity check requires sibling/installed `gauge-rope` (set GAUGE_ROPE_ROOT).",
    )
    GradedGaugeGQAAttention128 = graded_gqa_128.GradedGaugeGQAAttention128

    torch.manual_seed(42)
    pt_attn = GradedGaugeGQAAttention128(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_vault=1,
        n_abelian=2,
        d_gate_ema=32,
        rope_base=500_000.0,
        split_bf16=True,
        vault_lambda=5e-4,
    ).eval()

    cfg, j_params = pytorch_graded_gqa128_to_jax_params(pt_attn)
    x_np = np.random.default_rng(123).normal(0.0, 0.5, size=(2, 24, d_model)).astype(np.float32)
    target_np = np.random.default_rng(456).normal(0.0, 0.5, size=(2, 24, d_model)).astype(np.float32)

    # PyTorch fwd + bwd
    x_pt = torch.tensor(x_np, requires_grad=True)
    y_pt, _ = pt_attn(x_pt)
    loss_pt = ((y_pt - torch.tensor(target_np)) ** 2).mean()
    loss_pt.backward()

    # JAX fwd + bwd
    target_j = jnp.asarray(target_np)

    def _loss_fn(p: dict, x_in: jax.Array) -> jax.Array:
        y_j, _ = jax_graded_gqa128_forward(cfg, p, x_in)
        return jnp.mean((y_j - target_j) ** 2)

    y_jax, _ = jax_graded_gqa128_forward(cfg, j_params, jnp.asarray(x_np))
    fwd_err = float(np.max(np.abs(np.asarray(y_jax) - y_pt.detach().numpy())))
    assert fwd_err < 1e-5, f"Forward mismatch ({d_model}, {n_heads}:{n_kv_heads}): {fwd_err}"

    grad_p, grad_x = jax.grad(_loss_fn, argnums=(0, 1))(j_params, jnp.asarray(x_np))
    dx_err = float(np.max(np.abs(np.asarray(grad_x) - x_pt.grad.numpy())))
    assert dx_err < 2e-5, f"Input grad mismatch: {dx_err}"

    pt_map = {
        "w_qkv": pt_attn.qkv_compact.weight.grad.numpy().T,
        "w_o": pt_attn.o_proj.weight.grad.numpy().T,
        "w_axis": pt_attn.axis_proj.weight.grad.numpy().T,
        "w_u": pt_attn.u_proj.weight.grad.numpy().T,
        "gamma_logit": pt_attn.gamma_logit.grad.numpy(),
        "alpha": pt_attn.alpha.grad.numpy(),
        "eps_logit": pt_attn.eps_logit.grad.numpy(),
        "eta": pt_attn.eta.grad.numpy(),
    }
    for name, pt_g in pt_map.items():
        err = float(np.max(np.abs(np.asarray(grad_p[name]) - pt_g)))
        assert err < 5e-5, f"Param grad mismatch for {name}: {err}"


def test_jax_graded_gqa128_strict_causality_and_jit_decode_parity() -> None:
    cfg = JaxGradedGQA128Config(
        d_model=1024,
        n_heads=8,
        n_kv_heads=4,
        n_vault=1,
        n_abelian=2,
        scan_backend="associative",
        split_bf16=True,
    )
    params = init_jax_graded_gqa128_params(cfg, jax.random.PRNGKey(0))
    T = 20
    x = jax.random.normal(jax.random.PRNGKey(1), (2, T, cfg.d_model), dtype=jnp.float32) * 0.5

    # 1. Exact strict causality (0.000000 future leak)
    y_base, _ = jax_graded_gqa128_forward(cfg, params, x)
    x_pert = x.at[:, 12:, :].set(jax.random.normal(jax.random.PRNGKey(2), (2, T - 12, cfg.d_model)))
    y_pert, _ = jax_graded_gqa128_forward(cfg, params, x_pert)
    leak = float(jnp.max(jnp.abs(y_base[:, :12, :] - y_pert[:, :12, :])))
    assert leak == 0.0, f"Future leak detected: {leak}"

    # 2. Prefill + static-shape `jax.jit` T=1 autoregressive decode parity (zero recompilation!)
    cache = init_jax_graded_kv_cache(cfg, batch_size=2, max_seq_len=32, dtype=jnp.float32)
    y_pre, cache = jax_graded_gqa128_kv_step(cfg, params, x[:, :8, :], cache, start_pos=0)
    assert float(jnp.max(jnp.abs(y_pre - y_base[:, :8, :]))) < 1e-5

    jit_step = jax.jit(lambda p, xs, c, pos: jax_graded_gqa128_decode_step(cfg, p, xs, c, pos))
    outs = [y_pre]
    for t in range(8, T):
        y_t, cache = jit_step(params, x[:, t : t + 1, :], cache, jnp.asarray(t, dtype=jnp.int32))
        outs.append(y_t)
    y_dec = jnp.concatenate(outs, axis=1)
    dec_err = float(jnp.max(jnp.abs(y_dec - y_base)))
    assert dec_err < 1e-5, f"Streaming decode mismatch vs parallel prefill: {dec_err}"
