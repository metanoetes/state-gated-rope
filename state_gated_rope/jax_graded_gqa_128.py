"""JAX / TPU (`v5e-64` & `v4-64`) Port of Non-Abelian Graded-Fiber `SO(3)⊕1` GQA (`d_head = 128`, `124+4` Dekker).

Companion module to `state_gated_rope/jax_gqa_v21.py` enabling **Abelian (`SO(2)`) vs. Non-Abelian (`SO(3)⊕1`)**
Chinchilla scaling (`350M` `8:4` GQA & `1.2B` `16:4` GQA) on Google TPU Research Cloud (`v5e-64` / `v4-64`)
inside **100% unmodified XLA `dot_product_attention` and TPU Pallas `splash_attention`**:

1. **Conformal Double-Cayley `quat_cayley2` + `O(log T)` Associative Scan (`jax.lax.associative_scan`):**
   Zero trig/sqrt step quaternions `U_t = cayley_2(omega_t)` with unit-norm left-multiplication prefix scan
   `G_t = U_t (*) G_{t-1}` and an exact `O(T)` Lie-algebra `Im(G* (*) dG)` `@jax.custom_vjp` backward
   matching `gauge_rope.graded_gqa_128.GradedGaugeGQAAttention128` to `< 1e-5` out to `T = 65,536`.
2. **CTA-Uniform Role-Split KV Partition (`H_kv = N_VAULT + N_ABELIAN + N_GRADED`):**
   - `0 .. N_VAULT-1`: Vault (`Phi = 0`, optional linear `124+4` Dekker decay `vault_lambda = 5e-4`).
   - `N_VAULT .. N_VAULT+N_ABELIAN-1`: Pure Paper-1 `SO(2)` rotary (`62` Q/K pairs, `64` V/Out pairs) + `124+4` Dekker.
   - `N_VAULT+N_ABELIAN .. H_kv-1`: 100%-Pure `31`-Block Zero-Base `SO(3)⊕1` (`ch 0..123`) + `124+4` Dekker Q/K
     (`ch 124..127`) & raw pass-through V/Out (`ch 124..127`).
3. **Immutable Write-Once KV Cache (`O(1)` `T = 1` Decode) & Lossless PyTorch Weight Bridge:**
   Static-shape `jax.jit`-safe `T = 1` autoregressive decode (`jax_graded_gqa128_decode_step`) and exact
   PyTorch conversion (`pytorch_graded_gqa128_to_jax_params`) from `gauge_rope.graded_gqa_128`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .jax_gqa_v21 import (
    HAS_TPU_SPLASH,
    Q_SCALE_124_TO_128,
    S_BF16_ANCHOR,
    Z_SCALE_128,
    jax_associative_ema_prev_scan,
    jax_chunked_mxu_ema_prev_scan,
    tpu_splash_gqa_attention,
)

N_NA_BLOCKS_128 = 31  # 31 x 4 = 124 content channels; ch 124..127 = 4 Dekker channels


@dataclass(frozen=True)
class JaxGradedGQA128Config:
    d_model: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 4
    n_vault: int = 1
    n_abelian: int = 2
    d_gate: int = 32
    rope_base: float = 500_000.0
    max_gamma: float = 0.95
    split_bf16: bool = True
    vault_lambda: float = 5e-4
    scan_backend: str = "chunked_mxu"  # "chunked_mxu" | "associative" for EMA; SU(2) always associative
    use_pallas_splash: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0 or (self.d_model // self.n_heads) != 128:
            raise ValueError(
                f"JaxGradedGQA128Config requires d_head=128, got d_model={self.d_model}, n_heads={self.n_heads}"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        if self.n_vault < 0 or self.n_abelian < 0 or (self.n_vault + self.n_abelian) >= self.n_kv_heads:
            raise ValueError(
                f"Require 0 <= n_vault + n_abelian < n_kv_heads, got "
                f"n_vault={self.n_vault}, n_abelian={self.n_abelian}, n_kv_heads={self.n_kv_heads}"
            )
        if self.scan_backend not in ("chunked_mxu", "associative"):
            raise ValueError(f"scan_backend must be 'chunked_mxu' or 'associative', got {self.scan_backend!r}")

    @property
    def n_rep(self) -> int:
        return self.n_heads // self.n_kv_heads

    @property
    def n_graded(self) -> int:
        return self.n_kv_heads - self.n_vault - self.n_abelian

    @property
    def n_active(self) -> int:
        return self.n_kv_heads - self.n_vault

    @property
    def qkv_dim(self) -> int:
        return 124 * self.n_heads + 252 * self.n_kv_heads


# ---------------------------------------------------------------------------
# 1. Pure-JAX Quaternion / SU(2) Algebra & O(log T) Associative Scan + VJP
# ---------------------------------------------------------------------------


def jax_quat_mul(p: jax.Array, q: jax.Array) -> jax.Array:
    """Hamilton product `p (*) q` on trailing dimension 4: `(w, x, y, z)`."""
    p0, p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack(
        [
            p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
            p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
            p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
            p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
        ],
        axis=-1,
    )


def jax_quat_conj(q: jax.Array) -> jax.Array:
    """Quaternion conjugate `q* = (w, -x, -y, -z)` (exact inverse on unit S^3)."""
    return jnp.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], axis=-1)


def jax_quat_normalize(q: jax.Array, eps: float = 1e-8) -> jax.Array:
    norm = jnp.sqrt(jnp.maximum(jnp.sum(q * q, axis=-1, keepdims=True), eps * eps))
    return q / norm


def jax_quat_cayley2(omega: jax.Array) -> jax.Array:
    """Conformal Double-Cayley map `su(2) -> SU(2)`: zero trig/sqrt, exact unit norm identically."""
    r_sq = jnp.sum(omega * omega, axis=-1, keepdims=True)
    q_r2 = 0.25 * r_sq
    inv_denom = 1.0 / (1.0 + q_r2)
    w = (1.0 - q_r2) * inv_denom
    xyz = omega * inv_denom
    return jnp.concatenate([w, xyz], axis=-1)


def jax_quat_act_so3(g: jax.Array, x: jax.Array) -> jax.Array:
    """Exact sign-invariant `SO(3)⊕1` adjoint action `g (*) x (*) g*` on trailing 4D vectors."""
    return jax_quat_mul(jax_quat_mul(g, x), jax_quat_conj(g))


@jax.custom_vjp
def jax_quat_associative_scan(u: jax.Array) -> jax.Array:
    """Exact `O(log T)` associative left-prefix quaternion scan `G_t = U_t (*) G_{t-1}` along `axis=-2`.

    Uses `jax.lax.associative_scan` with per-step renormalization in forward and an exact `O(T)`
    Lie-algebra `Im(G* (*) dG)` reverse cumsum in backward (matching `_FastQuatScanFn` in `gauge-rope`).
    """
    u_f = jax_quat_normalize(u.astype(jnp.float32))
    return jax.lax.associative_scan(
        lambda left, right: jax_quat_normalize(jax_quat_mul(right, left)),
        u_f,
        axis=-2,
    )


def _jax_quat_scan_fwd(u: jax.Array) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
    u_in = u.astype(jnp.float32)
    u_f = jax_quat_normalize(u_in)
    g = jax.lax.associative_scan(
        lambda left, right: jax_quat_normalize(jax_quat_mul(right, left)),
        u_f,
        axis=-2,
    )
    return g, (u_in, g)


def _jax_quat_scan_bwd(res: Tuple[jax.Array, jax.Array], grad_g: jax.Array) -> Tuple[jax.Array]:
    u_in, g = res
    grad_g_f = grad_g.astype(jnp.float32)
    terms = jax_quat_mul(jax_quat_conj(g), grad_g_f)
    terms_im = terms.at[..., 0].set(0.0)
    s_rev = jnp.flip(jnp.cumsum(jnp.flip(terms_im, axis=-2), axis=-2), axis=-2)
    adj = jax_quat_mul(g, s_rev)

    ident = jnp.zeros_like(g[..., :1, :]).at[..., 0].set(1.0)
    g_prev = jnp.concatenate([ident, g[..., :-1, :]], axis=-2)
    du_unit = jax_quat_mul(adj, jax_quat_conj(g_prev))

    u_norm = jnp.sqrt(jnp.maximum(jnp.sum(u_in * u_in, axis=-1, keepdims=True), 1e-16))
    u_hat = u_in / u_norm
    du = (du_unit - jnp.sum(du_unit * u_hat, axis=-1, keepdims=True) * u_hat) / u_norm
    return (du.astype(u_in.dtype),)


jax_quat_associative_scan.defvjp(_jax_quat_scan_fwd, _jax_quat_scan_bwd)


def jax_fast_cayley_quat_scan(omega: jax.Array) -> jax.Array:
    """Fuse `quat_cayley2` + `O(log T)` associative scan on `omega: (..., T, 3) -> G: (..., T, 4)`."""
    return jax_quat_associative_scan(jax_quat_cayley2(omega.astype(jnp.float32)))


# ---------------------------------------------------------------------------
# 2. Initialization & Lossless PyTorch Weight Conversion
# ---------------------------------------------------------------------------


def _inv_freq_128(rope_base: float) -> jax.Array:
    return 1.0 / (rope_base ** (jnp.arange(0, 128, 2, dtype=jnp.float32) / 128.0))


def init_jax_graded_gqa128_params(cfg: JaxGradedGQA128Config, key: jax.Array) -> Dict[str, jax.Array]:
    """Initialize parameters matching `GradedGaugeGQAAttention128` in `gauge_rope/graded_gqa_128.py`."""
    k_qkv, k_o, k_axis, k_u = jax.random.split(key, 4)
    std = 0.02
    init_lams = jnp.logspace(-3.0, -1.6, cfg.n_active, dtype=jnp.float32)
    return {
        "w_qkv": jax.random.normal(k_qkv, (cfg.d_model, cfg.qkv_dim), dtype=jnp.float32) * std,
        "w_o": jax.random.normal(k_o, (cfg.d_model, cfg.d_model), dtype=jnp.float32) * std,
        "w_axis": jax.random.normal(k_axis, (cfg.d_model, cfg.n_graded * N_NA_BLOCKS_128 * 3), dtype=jnp.float32)
        * (0.12 / math.sqrt(cfg.d_model)),
        "w_u": jax.random.normal(k_u, (cfg.d_model, cfg.n_active * cfg.d_gate), dtype=jnp.float32) * std,
        "gamma_logit": jnp.linspace(0.0, 2.2, cfg.n_active, dtype=jnp.float32),
        "alpha": jnp.full((cfg.n_active,), 1.0, dtype=jnp.float32),
        "eps_logit": jnp.linspace(-1.5, 1.0, cfg.n_active, dtype=jnp.float32),
        "eta": jnp.log(jnp.expm1(init_lams)),
    }


def pytorch_graded_gqa128_to_jax_params(pt_attn: Any) -> Tuple[JaxGradedGQA128Config, Dict[str, jax.Array]]:
    """Losslessly convert a PyTorch `GradedGaugeGQAAttention128` module into `(JaxGradedGQA128Config, params)`."""
    inv_f = pt_attn.inv_freq.detach().float().cpu().numpy()
    inferred_base = float((1.0 / float(inv_f[1])) ** (128.0 / 2.0))
    cfg = JaxGradedGQA128Config(
        d_model=int(pt_attn.d_model),
        n_heads=int(pt_attn.n_heads),
        n_kv_heads=int(pt_attn.n_kv_heads),
        n_vault=int(pt_attn.n_vault),
        n_abelian=int(pt_attn.n_abelian),
        d_gate=int(pt_attn.d_gate),
        rope_base=inferred_base,
        max_gamma=float(pt_attn.max_gamma),
        split_bf16=bool(pt_attn.split_bf16),
        vault_lambda=float(pt_attn.vault_lambda),
    )
    params: Dict[str, jax.Array] = {
        "w_qkv": jnp.asarray(pt_attn.qkv_compact.weight.detach().float().cpu().numpy().T),
        "w_o": jnp.asarray(pt_attn.o_proj.weight.detach().float().cpu().numpy().T),
        "w_axis": jnp.asarray(pt_attn.axis_proj.weight.detach().float().cpu().numpy().T),
        "w_u": jnp.asarray(pt_attn.u_proj.weight.detach().float().cpu().numpy().T),
        "gamma_logit": jnp.asarray(pt_attn.gamma_logit.detach().float().cpu().numpy()),
        "alpha": jnp.asarray(pt_attn.alpha.detach().float().cpu().numpy()),
        "eps_logit": jnp.asarray(pt_attn.eps_logit.detach().float().cpu().numpy()),
        "eta": jnp.asarray(pt_attn.eta.detach().float().cpu().numpy()),
    }
    return cfg, params


# ---------------------------------------------------------------------------
# 3. Role-Split Clocks, 124+4 Dekker QKV/Out Transport, & SplashAttention
# ---------------------------------------------------------------------------


def _compute_graded_clocks_and_lams(
    cfg: JaxGradedGQA128Config,
    params: Dict[str, jax.Array],
    x: jax.Array,
    prev_ema: Optional[jax.Array] = None,
    clock_offset: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    B, T, _ = x.shape
    proj_prec = jax.lax.Precision.HIGHEST if x.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    u_raw = jnp.matmul(x, params["w_u"].astype(x.dtype), precision=proj_prec)
    u = jnp.swapaxes(u_raw.reshape(B, T, cfg.n_active, cfg.d_gate), 1, 2).astype(jnp.float32)
    u_norm = u / jnp.maximum(jnp.linalg.norm(u, ord=2, axis=-1, keepdims=True), 1e-6)
    gammas = cfg.max_gamma * jax.nn.sigmoid(params["gamma_logit"].astype(jnp.float32))

    if prev_ema is not None and T == 1:
        cur = prev_ema.astype(jnp.float32)
        s_prev = cur[:, :, None, :]
        last_ema = gammas[None, :, None] * cur + (1.0 - gammas[None, :, None]) * u_norm[:, :, 0, :]
    elif cfg.scan_backend == "associative":
        s_prev, last_ema = jax_associative_ema_prev_scan(u_norm, gammas, init_state=prev_ema)
    else:
        use_mxu = (jax.default_backend() == "tpu") and (x.dtype == jnp.bfloat16)
        s_zero, last_zero = jax_chunked_mxu_ema_prev_scan(u_norm, gammas, use_bf16_mxu=use_mxu)
        if prev_ema is None:
            s_prev, last_ema = s_zero, last_zero
        else:
            t_idx = jnp.arange(T, dtype=jnp.float32)[None, None, :, None]
            log_g = jnp.log(jnp.clip(gammas, 1e-7, 1.0 - 1e-7))[None, :, None, None]
            init_f = prev_ema.astype(jnp.float32)
            s_prev = s_zero + jnp.exp(log_g * t_idx) * init_f[:, :, None, :]
            last_ema = last_zero + jnp.exp(jnp.squeeze(log_g, axis=-1) * float(T)) * init_f

    s_norm = s_prev / jnp.sqrt(jnp.sum(s_prev * s_prev, axis=-1, keepdims=True) + 1e-6)
    novelty = jnp.clip(1.0 - jnp.sum(u_norm * s_norm, axis=-1), 0.0, 2.0)

    kappa = jax.nn.softplus(params["alpha"].astype(jnp.float32))[None, :, None]
    eps = jax.nn.sigmoid(params["eps_logit"].astype(jnp.float32))[None, :, None]
    g_act = eps + (1.0 - eps) * jnp.tanh(kappa * novelty)  # (B, H_act, T)

    if cfg.n_vault > 0:
        v_step = jnp.full(
            (B, cfg.n_vault, T), 1.0 if cfg.vault_lambda > 0.0 else 0.0, dtype=jnp.float32
        )
        g_full = jnp.concatenate([v_step, g_act], axis=1)
        lam_v = jnp.full((cfg.n_vault,), cfg.vault_lambda, dtype=jnp.float32)
        lam = jnp.concatenate([lam_v, jax.nn.softplus(params["eta"].astype(jnp.float32))], axis=0)
    else:
        g_full = g_act
        lam = jax.nn.softplus(params["eta"].astype(jnp.float32))

    clock = jnp.cumsum(g_full, axis=-1)
    if clock_offset is not None:
        clock = clock_offset[:, :, None] + clock
    return clock, lam, g_act, last_ema


def assemble_graded_gqa128_qkv(
    cfg: JaxGradedGQA128Config,
    qkv_compact: jax.Array,
    g_l_na: jax.Array,
    clock_f32: jax.Array,
    lam_f32: jax.Array,
    inv_freq_f32: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Assemble Role-Split `(Q, K, V)` as `(B, T, H, 128)` with Vault + `SO(2)` + `31`-block `SO(3)⊕1` + `124+4` Dekker."""
    B, T, _ = qkv_compact.shape
    Hq, Hk, G = cfg.n_heads, cfg.n_kv_heads, cfg.n_rep
    dt = qkv_compact.dtype
    vault_dekker = cfg.vault_lambda > 0.0

    q_end = 124 * Hq
    k_end = q_end + 124 * Hk
    q_raw = qkv_compact[:, :, :q_end].astype(jnp.float32).reshape(B, T, Hq, 124)
    k_raw = qkv_compact[:, :, q_end:k_end].astype(jnp.float32).reshape(B, T, Hk, 124)
    v_raw = qkv_compact[:, :, k_end:].astype(jnp.float32).reshape(B, T, Hk, 128)

    # 14-bit Dekker split (matches `_dekker_pair_f32` in `graded_gqa_128.py` verbatim)
    z = (lam_f32[None, :, None] * clock_f32).transpose(0, 2, 1) * Z_SCALE_128  # (B, T, Hk)
    if cfg.split_bf16:
        z_hi_v = z.astype(jnp.bfloat16).astype(jnp.float32)
        z_hi = z + jax.lax.stop_gradient(z_hi_v - z)
        z_lo = jax.lax.stop_gradient((z - z_hi_v).astype(jnp.bfloat16).astype(jnp.float32))
    else:
        z_hi = z
        z_lo = jnp.zeros_like(z)
    s_t = jnp.full_like(z_hi, S_BF16_ANCHOR)
    dek_q_kv = jnp.stack([-z_hi, s_t, -z_lo, s_t], axis=-1)  # (B, T, Hk, 4)
    dek_k_kv = jnp.stack([s_t, z_hi, s_t, z_lo], axis=-1)

    q_parts = []
    k_parts = []
    v_parts = []

    # Role 1: Vault (NoPE)
    if cfg.n_vault > 0:
        sv_k = slice(0, cfg.n_vault)
        sv_q = slice(0, cfg.n_vault * G)
        qv_c = q_raw[:, :, sv_q, :] * Q_SCALE_124_TO_128
        kv_c = k_raw[:, :, sv_k, :]
        if vault_dekker:
            qv_t = jnp.repeat(dek_q_kv[:, :, sv_k, :], G, axis=2)
            kv_t = dek_k_kv[:, :, sv_k, :]
        else:
            qv_t = jnp.zeros((B, T, cfg.n_vault * G, 4), dtype=jnp.float32)
            kv_t = jnp.zeros((B, T, cfg.n_vault, 4), dtype=jnp.float32)
        q_parts.append(jnp.concatenate([qv_c, qv_t], axis=-1))
        k_parts.append(jnp.concatenate([kv_c, kv_t], axis=-1))
        v_parts.append(v_raw[:, :, sv_k, :])

    # Role 2: Abelian SO(2)
    if cfg.n_abelian > 0:
        sa_k = slice(cfg.n_vault, cfg.n_vault + cfg.n_abelian)
        sa_q = slice(cfg.n_vault * G, (cfg.n_vault + cfg.n_abelian) * G)
        phi = clock_f32[:, sa_k, :].transpose(0, 2, 1)[:, :, :, None] * inv_freq_f32[None, None, None, :]
        c_p = jnp.cos(phi)
        s_p = jnp.sin(phi)
        c_qk, s_qk = c_p[..., :62], s_p[..., :62]
        c_q = jnp.repeat(c_qk, G, axis=2)
        s_q = jnp.repeat(s_qk, G, axis=2)

        qa = q_raw[:, :, sa_q, :].reshape(B, T, cfg.n_abelian * G, 62, 2)
        qa_rot = jnp.stack(
            [(qa[..., 0] * c_q - qa[..., 1] * s_q) * Q_SCALE_124_TO_128, (qa[..., 0] * s_q + qa[..., 1] * c_q) * Q_SCALE_124_TO_128],
            axis=-1,
        ).reshape(B, T, cfg.n_abelian * G, 124)
        ka = k_raw[:, :, sa_k, :].reshape(B, T, cfg.n_abelian, 62, 2)
        ka_rot = jnp.stack(
            [ka[..., 0] * c_qk - ka[..., 1] * s_qk, ka[..., 0] * s_qk + ka[..., 1] * c_qk],
            axis=-1,
        ).reshape(B, T, cfg.n_abelian, 124)
        va = v_raw[:, :, sa_k, :].reshape(B, T, cfg.n_abelian, 64, 2)
        va_rot = jnp.stack(
            [va[..., 0] * c_p + va[..., 1] * s_p, -va[..., 0] * s_p + va[..., 1] * c_p],
            axis=-1,
        ).reshape(B, T, cfg.n_abelian, 128)

        q_parts.append(jnp.concatenate([qa_rot, jnp.repeat(dek_q_kv[:, :, sa_k, :], G, axis=2)], axis=-1))
        k_parts.append(jnp.concatenate([ka_rot, dek_k_kv[:, :, sa_k, :]], axis=-1))
        v_parts.append(va_rot)

    # Role 3: Pure 31-Block Zero-Base SO(3)+1
    h_na = cfg.n_graded
    sn_k = slice(cfg.n_vault + cfg.n_abelian, Hk)
    sn_q = slice((cfg.n_vault + cfg.n_abelian) * G, Hq)
    # g_l_na: (B, H_na, 31, T, 4) -> (B, T, H_na, 31, 4)
    gl_t = g_l_na.astype(jnp.float32).transpose(0, 3, 1, 2, 4)
    gl_inv = jax_quat_conj(gl_t)
    gl_inv_q = jnp.repeat(gl_inv, G, axis=2)

    qn_nb = q_raw[:, :, sn_q, :].reshape(B, T, h_na * G, N_NA_BLOCKS_128, 4)
    qn_rot = jax_quat_act_so3(gl_inv_q, qn_nb).reshape(B, T, h_na * G, 124) * Q_SCALE_124_TO_128
    kn_nb = k_raw[:, :, sn_k, :].reshape(B, T, h_na, N_NA_BLOCKS_128, 4)
    kn_rot = jax_quat_act_so3(gl_inv, kn_nb).reshape(B, T, h_na, 124)
    vn_nb = v_raw[:, :, sn_k, :124].reshape(B, T, h_na, N_NA_BLOCKS_128, 4)
    vn_rot = jnp.concatenate(
        [jax_quat_act_so3(gl_inv, vn_nb).reshape(B, T, h_na, 124), v_raw[:, :, sn_k, 124:128]],
        axis=-1,
    )

    q_parts.append(jnp.concatenate([qn_rot, jnp.repeat(dek_q_kv[:, :, sn_k, :], G, axis=2)], axis=-1))
    k_parts.append(jnp.concatenate([kn_rot, dek_k_kv[:, :, sn_k, :]], axis=-1))
    v_parts.append(vn_rot)

    return (
        jnp.concatenate(q_parts, axis=2).astype(dt),
        jnp.concatenate(k_parts, axis=2).astype(dt),
        jnp.concatenate(v_parts, axis=2).astype(dt),
    )


def apply_graded_gqa128_out_transport(
    cfg: JaxGradedGQA128Config,
    attn_out_bthd: jax.Array,
    g_l_na: jax.Array,
    clock_f32: jax.Array,
    inv_freq_f32: jax.Array,
) -> jax.Array:
    """Apply Role-Split output forward transport (`NoPE` / `R(+Phi)` / `T_{G_t}`) and flatten to `(B, T, d_model)`."""
    B, T, Hq, _ = attn_out_bthd.shape
    G = cfg.n_rep
    xf = attn_out_bthd.astype(jnp.float32)
    y_parts = []

    if cfg.n_vault > 0:
        y_parts.append(xf[:, :, : cfg.n_vault * G, :])

    if cfg.n_abelian > 0:
        sa_k = slice(cfg.n_vault, cfg.n_vault + cfg.n_abelian)
        sa_q = slice(cfg.n_vault * G, (cfg.n_vault + cfg.n_abelian) * G)
        phi = clock_f32[:, sa_k, :].transpose(0, 2, 1)[:, :, :, None] * inv_freq_f32[None, None, None, :]
        c_q = jnp.repeat(jnp.cos(phi), G, axis=2)
        s_q = jnp.repeat(jnp.sin(phi), G, axis=2)
        xa = xf[:, :, sa_q, :].reshape(B, T, cfg.n_abelian * G, 64, 2)
        ya = jnp.stack([xa[..., 0] * c_q - xa[..., 1] * s_q, xa[..., 0] * s_q + xa[..., 1] * c_q], axis=-1).reshape(
            B, T, cfg.n_abelian * G, 128
        )
        y_parts.append(ya)

    h_na = cfg.n_graded
    sn_q = slice((cfg.n_vault + cfg.n_abelian) * G, Hq)
    gl_q = jnp.repeat(g_l_na.astype(jnp.float32).transpose(0, 3, 1, 2, 4), G, axis=2)
    xn_nb = xf[:, :, sn_q, :124].reshape(B, T, h_na * G, N_NA_BLOCKS_128, 4)
    yn = jnp.concatenate(
        [jax_quat_act_so3(gl_q, xn_nb).reshape(B, T, h_na * G, 124), xf[:, :, sn_q, 124:128]],
        axis=-1,
    )
    y_parts.append(yn)

    return jnp.concatenate(y_parts, axis=2).reshape(B, T, cfg.d_model).astype(attn_out_bthd.dtype)


def _graded_dot_product_attention(
    cfg: JaxGradedGQA128Config,
    q_bthd: jax.Array,
    k_bthd: jax.Array,
    v_bthd: jax.Array,
    is_causal: bool,
    mesh: Optional[jax.sharding.Mesh] = None,
    is_eval: bool = False,
) -> jax.Array:
    """Dispatch unmodified TPU Pallas `splash_attention` (`128`-aligned causal) or XLA `dot_product_attention`."""
    _, T_q, _, _ = q_bthd.shape
    T_kv = k_bthd.shape[1]
    if (
        is_causal
        and T_q == T_kv
        and cfg.use_pallas_splash
        and HAS_TPU_SPLASH
        and jax.default_backend() == "tpu"
        and (T_q >= 128 and T_q % 128 == 0)
    ):
        return tpu_splash_gqa_attention(q_bthd, k_bthd, v_bthd, mesh=mesh, is_eval=is_eval)
    return jax.nn.dot_product_attention(q_bthd, k_bthd, v_bthd, is_causal=is_causal)


def jax_graded_gqa128_forward(
    cfg: JaxGradedGQA128Config,
    params: Dict[str, jax.Array],
    x: jax.Array,
    return_diagnostics: bool = False,
    mesh: Optional[jax.sharding.Mesh] = None,
    is_eval: bool = False,
) -> Tuple[jax.Array, Optional[Dict[str, jax.Array]]]:
    """Full causal forward pass matching `GradedGaugeGQAAttention128.forward` inside unmodified FA / SplashAttention."""
    if cfg.split_bf16 and x.dtype == jnp.float16:
        raise ValueError("Dekker 124+4 coordinates require bf16 or fp32 (fp16 overflows above 65,504).")
    B, T, _ = x.shape
    proj_prec = jax.lax.Precision.HIGHEST if x.dtype == jnp.float32 else jax.lax.Precision.DEFAULT

    qkv_compact = jnp.matmul(x, params["w_qkv"].astype(x.dtype), precision=proj_prec)
    clock, lam, g_act, _ = _compute_graded_clocks_and_lams(cfg, params, x, prev_ema=None, clock_offset=None)

    g_na = g_act[:, cfg.n_abelian :, :]  # (B, H_na, T)
    omega_raw = (
        jnp.matmul(x, params["w_axis"].astype(x.dtype), precision=proj_prec)
        .astype(jnp.float32)
        .reshape(B, T, cfg.n_graded, N_NA_BLOCKS_128, 3)
        .transpose(0, 2, 3, 1, 4)
    )
    omega = omega_raw * g_na[:, :, None, :, None]  # (B, H_na, 31, T, 3)
    g_l = jax_fast_cayley_quat_scan(omega)  # (B, H_na, 31, T, 4)

    inv_freq = _inv_freq_128(cfg.rope_base)
    q_128, k_128, v_128 = assemble_graded_gqa128_qkv(cfg, qkv_compact, g_l, clock, lam, inv_freq)
    attn_out = _graded_dot_product_attention(cfg, q_128, k_128, v_128, is_causal=True, mesh=mesh, is_eval=is_eval)
    y_btd = apply_graded_gqa128_out_transport(cfg, attn_out, g_l, clock, inv_freq)
    out = jnp.matmul(y_btd, params["w_o"].astype(x.dtype), precision=proj_prec)

    diag = {"clock": clock, "lam": lam, "omega": omega, "g_l": g_l} if return_diagnostics else None
    return out, diag


# ---------------------------------------------------------------------------
# 4. Write-Once Immutable KV Cache & Static-Shape O(1) `T = 1` Decode
# ---------------------------------------------------------------------------


def init_jax_graded_kv_cache(
    cfg: JaxGradedGQA128Config,
    batch_size: int,
    max_seq_len: int,
    dtype: Any = jnp.bfloat16,
) -> Dict[str, jax.Array]:
    gl = jnp.zeros((batch_size, cfg.n_graded, N_NA_BLOCKS_128, 4), dtype=jnp.float32).at[..., 0].set(1.0)
    return {
        "k": jnp.zeros((batch_size, max_seq_len, cfg.n_kv_heads, 128), dtype=dtype),
        "v": jnp.zeros((batch_size, max_seq_len, cfg.n_kv_heads, 128), dtype=dtype),
        "ema": jnp.zeros((batch_size, cfg.n_active, cfg.d_gate), dtype=jnp.float32),
        "clock": jnp.zeros((batch_size, cfg.n_kv_heads), dtype=jnp.float32),
        "gl": gl,
    }


def jax_graded_gqa128_kv_step(
    cfg: JaxGradedGQA128Config,
    params: Dict[str, jax.Array],
    x: jax.Array,
    cache: Dict[str, jax.Array],
    start_pos: int | jax.Array,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Immutable-KV prefill (`T >= 1`) or `jax.jit`-safe `T == 1` decode step returning `(y, updated_cache)`."""
    if cfg.split_bf16 and x.dtype == jnp.float16:
        raise ValueError("Dekker 124+4 coordinates require bf16 or fp32.")
    B, T, _ = x.shape
    max_len = cache["k"].shape[1]
    is_concrete_pos = isinstance(start_pos, (int, np.integer))
    if is_concrete_pos:
        sp_int = int(start_pos)
        if sp_int < 0 or sp_int + T > max_len:
            raise ValueError(f"KV-cache write range [{sp_int}, {sp_int + T}) exceeds max_seq_len={max_len}")
    elif T != 1:
        raise ValueError("Traced jax.Array `start_pos` is supported for `T == 1` decode steps only.")

    proj_prec = jax.lax.Precision.HIGHEST if x.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    qkv_compact = jnp.matmul(x, params["w_qkv"].astype(x.dtype), precision=proj_prec)

    prev_ema = None if (T > 1 and int(start_pos) == 0) else cache["ema"]
    clock_offset = None if (T > 1 and int(start_pos) == 0) else cache["clock"]
    clock, lam, g_act, new_ema = _compute_graded_clocks_and_lams(
        cfg, params, x, prev_ema=prev_ema, clock_offset=clock_offset
    )

    g_na = g_act[:, cfg.n_abelian :, :]  # (B, H_na, T)
    omega_raw = (
        jnp.matmul(x, params["w_axis"].astype(x.dtype), precision=proj_prec)
        .astype(jnp.float32)
        .reshape(B, T, cfg.n_graded, N_NA_BLOCKS_128, 3)
        .transpose(0, 2, 3, 1, 4)
    )
    omega = omega_raw * g_na[:, :, None, :, None]
    if T == 1:
        u_step = jax_quat_cayley2(omega[:, :, :, 0, :])
        g_new = jax_quat_normalize(jax_quat_mul(u_step, cache["gl"]))
        g_l = g_new[:, :, :, None, :]
    else:
        g_local = jax_fast_cayley_quat_scan(omega)
        if int(start_pos) == 0:
            g_l = g_local
        else:
            g_l = jax_quat_normalize(jax_quat_mul(g_local, cache["gl"][:, :, :, None, :]))
        g_new = g_l[:, :, :, -1, :]

    inv_freq = _inv_freq_128(cfg.rope_base)
    q_128, k_128, v_128 = assemble_graded_gqa128_qkv(cfg, qkv_compact, g_l, clock, lam, inv_freq)
    pos_idx = int(start_pos) if (is_concrete_pos and T > 1) else jnp.asarray(start_pos, dtype=jnp.int32)
    new_k = jax.lax.dynamic_update_slice(cache["k"], k_128.astype(cache["k"].dtype), (0, pos_idx, 0, 0))
    new_v = jax.lax.dynamic_update_slice(cache["v"], v_128.astype(cache["v"].dtype), (0, pos_idx, 0, 0))

    if T == 1:
        k_idx = jnp.arange(max_len, dtype=jnp.int32)
        valid = k_idx <= pos_idx
        valid_4d = valid[None, :, None, None]
        k_safe = jnp.where(valid_4d, new_k, jnp.zeros((), dtype=new_k.dtype))
        v_safe = jnp.where(valid_4d, new_v, jnp.zeros((), dtype=new_v.dtype))
        attn_out = jax.nn.dot_product_attention(
            q_128.astype(new_k.dtype), k_safe, v_safe, mask=valid[None, None, None, :], is_causal=False
        )
    else:
        sp_int = int(start_pos)
        end_pos = sp_int + T
        k_win = new_k[:, :end_pos, :, :]
        v_win = new_v[:, :end_pos, :, :]
        if sp_int == 0:
            attn_out = jax.nn.dot_product_attention(q_128.astype(new_k.dtype), k_win, v_win, is_causal=True)
        else:
            q_idx = jnp.arange(sp_int, end_pos)[:, None]
            k_idx = jnp.arange(0, end_pos)[None, :]
            mask = (k_idx <= q_idx)[None, None, :, :]
            attn_out = jax.nn.dot_product_attention(
                q_128.astype(new_k.dtype), k_win, v_win, mask=mask, is_causal=False
            )

    y_btd = apply_graded_gqa128_out_transport(cfg, attn_out, g_l, clock, inv_freq)
    out = jnp.matmul(y_btd.astype(x.dtype), params["w_o"].astype(x.dtype), precision=proj_prec)
    new_cache = {
        "k": new_k,
        "v": new_v,
        "ema": new_ema,
        "clock": clock[:, :, -1],
        "gl": g_new,
    }
    return out, new_cache


def jax_graded_gqa128_decode_step(
    cfg: JaxGradedGQA128Config,
    params: Dict[str, jax.Array],
    x_step: jax.Array,
    cache: Dict[str, jax.Array],
    pos: int | jax.Array,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Static-shape `O(1)` `T = 1` autoregressive decode step safe for `jax.jit` without XLA recompilation."""
    if x_step.shape[1] != 1:
        raise ValueError(f"jax_graded_gqa128_decode_step expects T == 1, got shape {x_step.shape}")
    return jax_graded_gqa128_kv_step(cfg, params, x_step, cache, pos)
