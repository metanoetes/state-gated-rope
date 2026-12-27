"""JAX / TPU (`v5e-64` & `v4-64`) Port of v2.1 Grouped-Query Attention (`d_head = 128`) Helical State-Gated RoPE.

Prepared for **Google TPU Research Cloud (TRC)** Chinchilla scaling runs (`350M`, `1.2B`, `2.8B`):
1. **Parallel Associative & Two-Level TPU MXU (`128x128`) Block-Chunked Causal EMA Scans:**
   - `jax_associative_ema_prev_scan`: exact `O(log T)` parallel prefix scan via `jax.lax.associative_scan`
     over affine operators `(a_t, b_t) = (gamma, (1 - gamma) u_t)`.
   - `jax_chunked_mxu_ema_prev_scan`: two-level `C = 128` MXU-tile-aligned chunked GEMM scan matching
     `chunked_gqa_ema_prev_scan` in `state_gated_rope/gqa_v21.py` in `O(T)` memory.
2. **14-Bit Dekker Double-`bf16` Helical Split (`124 + 4 = 128`) with Exact Straight-Through Gradients:**
   Splits `z = (lambda_k * C_{t,k}) * (sqrt(128) / 4.0)` into `(z_hi, z_lo)` across channels `124..127`
   using `jax.lax.stop_gradient`, executing the entire 3D complex helix `exp((-lambda_k + i*theta_j)*Delta C)`
   inside **unmodified causal XLA `jax.nn.dot_product_attention` or TPU Pallas `splash_attention`**.
3. **Full Mode Coverage & Exact PyTorch Weight/Gradient Bridge:**
   Supports `clock_mode in {"ema", "linear", "fox"}` (including role-split hard-zero `eps_0 == 0` vault
   groups + uncapped `0.85` syntactic ruler group), `O(1)` immutable KV-cache `T = 1` decoding
   (`jax_helical_gqa_decode_step`), TPU FSDP/data `NamedSharding` mesh helpers, and lossless weight
   conversion from `state_gated_rope.gqa_v21.HelicalStateGatedGQA` (`< 1e-5` forward, decode, and `jax.grad` parity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

try:
    from jax.experimental.pallas.ops.tpu import splash_attention as tpu_splash

    HAS_TPU_SPLASH = True
except Exception:
    tpu_splash = None  # type: ignore[assignment]
    HAS_TPU_SPLASH = False

S_BF16_ANCHOR = 4.0
Z_SCALE_128 = math.sqrt(128.0) / S_BF16_ANCHOR  # 2 * sqrt(2)
Q_SCALE_124_TO_128 = math.sqrt(128.0 / 124.0)


@dataclass(frozen=True)
class JaxHelicalGQAConfig:
    d_model: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 4
    d_gate: int = 32
    rope_base: float = 500_000.0
    max_gamma: float = 0.95
    max_eps: float = 1.0
    n_zero_floor_groups: Optional[int] = None
    clock_mode: str = "ema"  # "ema" | "linear" | "fox"
    split_bf16: bool = True
    scan_backend: str = "chunked_mxu"  # "chunked_mxu" | "associative"
    use_pallas_splash: bool = True
    enable_jacobian: bool = False
    jacobian_eps: float = 1e-4
    jacobian_beta: float = 1.0
    jacobian_ruler_zero: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0 or (self.d_model // self.n_heads) != 128:
            raise ValueError(f"JaxHelicalGQAConfig requires d_head=128, got d_model={self.d_model}, n_heads={self.n_heads}")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        if self.clock_mode not in ("ema", "linear", "fox"):
            raise ValueError(f"clock_mode must be 'ema', 'linear', or 'fox', got {self.clock_mode!r}")
        if self.scan_backend not in ("chunked_mxu", "associative"):
            raise ValueError(f"scan_backend must be 'chunked_mxu' or 'associative', got {self.scan_backend!r}")
        if self.n_zero_floor_groups is not None and not (0 <= int(self.n_zero_floor_groups) <= self.n_kv_heads):
            raise ValueError(
                f"n_zero_floor_groups must be in [0, {self.n_kv_heads}], got {self.n_zero_floor_groups}"
            )
        if isinstance(self.jacobian_eps, bool) or not (math.isfinite(float(self.jacobian_eps)) and float(self.jacobian_eps) > 0.0):
            raise ValueError(f"jacobian_eps must be finite and > 0, got {self.jacobian_eps!r}")
        if isinstance(self.jacobian_beta, bool) or not (math.isfinite(float(self.jacobian_beta)) and float(self.jacobian_beta) >= 0.0):
            raise ValueError(f"jacobian_beta must be finite and >= 0, got {self.jacobian_beta!r}")

    @property
    def n_zero_floor(self) -> int:
        if self.clock_mode != "ema":
            return self.n_kv_heads
        if self.n_zero_floor_groups is None:
            return 1 if self.n_kv_heads > 1 else 0
        return int(self.n_zero_floor_groups)

    @property
    def n_vault_groups(self) -> int:
        if self.clock_mode == "fox":
            return 0
        if self.n_zero_floor_groups is None:
            return 1 if self.n_kv_heads > 1 else 0
        return int(self.n_zero_floor_groups)

    @property
    def qkv_dim(self) -> int:
        return 124 * self.n_heads + 252 * self.n_kv_heads

    @property
    def u_dim(self) -> int:
        return (self.d_gate * self.n_kv_heads) if self.clock_mode == "ema" else self.n_kv_heads


# ---------------------------------------------------------------------------
# 1. Parallel Associative Scan & Two-Level TPU MXU (128x128) Chunked EMA Scan
# ---------------------------------------------------------------------------


def jax_associative_ema_prev_scan(
    u: jax.Array,
    gammas: jax.Array,
    init_state: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Exact `O(log T)` parallel prefix EMA scan `S_{t-1}` for `u: (B, H_kv, T, D_g)` via `jax.lax.associative_scan`."""
    B, Hk, T, Dg = u.shape
    u_f = u.astype(jnp.float32)
    g_f = gammas.astype(jnp.float32)  # (Hk,)

    a = jnp.broadcast_to(g_f[None, :, None, None], (B, Hk, T, 1))
    b = (1.0 - g_f[None, :, None, None]) * u_f

    if init_state is not None:
        init_f = init_state.astype(jnp.float32)  # (B, Hk, Dg)
        b0 = b[:, :, :1, :] + (g_f[None, :, None, None] * init_f[:, :, None, :])
        b = jnp.concatenate([b0, b[:, :, 1:, :]], axis=2)
    else:
        init_f = jnp.zeros((B, Hk, Dg), dtype=jnp.float32)

    def _op(left: Tuple[jax.Array, jax.Array], right: Tuple[jax.Array, jax.Array]) -> Tuple[jax.Array, jax.Array]:
        a_l, b_l = left
        a_r, b_r = right
        return a_l * a_r, a_r * b_l + b_r

    _, s_all = jax.lax.associative_scan(_op, (a, b), axis=2)
    last_state = s_all[:, :, -1, :]
    s_prev = jnp.concatenate([init_f[:, :, None, :], s_all[:, :, :-1, :]], axis=2)
    return s_prev, last_state


def jax_chunked_mxu_ema_prev_scan(
    u: jax.Array,
    gammas: jax.Array,
    chunk_size: int = 128,
    use_bf16_mxu: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Two-level `C = 128` TPU MXU block-chunked causal EMA scan `S_{t-1}` in `O(T)` memory."""
    B, Hk, T, Dg = u.shape
    g_f = gammas.astype(jnp.float32)
    u_f = u.astype(jnp.float32)

    if T == 1:
        s_prev = jnp.zeros_like(u_f)
        last = (1.0 - g_f[None, :, None]) * u_f[:, :, 0, :]
        return s_prev, last

    C = min(chunk_size, T)
    n_chunks = (T + C - 1) // C
    T_pad = n_chunks * C
    if T_pad > T:
        u_pad = jnp.pad(u_f, ((0, 0), (0, 0), (0, T_pad - T), (0, 0)))
    else:
        u_pad = u_f

    u_chunks = u_pad.reshape(B, Hk, n_chunks, C, Dg)
    idx = jnp.arange(C, dtype=jnp.float32)
    diff = idx[:, None] - idx[None, :]
    end_off = (float(C) - 1.0) - idx
    log_g = jnp.log(jnp.maximum(g_f, 1e-7))

    w_end = (1.0 - g_f[:, None]) * jnp.exp(log_g[:, None] * end_off[None, :])
    if use_bf16_mxu:
        chunk_ends = jnp.einsum(
            "hc,bhncd->bhnd",
            w_end.astype(jnp.bfloat16),
            u_chunks.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
    else:
        chunk_ends = jnp.einsum("hc,bhncd->bhnd", w_end, u_chunks)

    if n_chunks > 1:
        n_idx = jnp.arange(n_chunks, dtype=jnp.float32)
        n_diff = jnp.maximum(n_idx[:, None] - n_idx[None, :] - 1.0, 0.0)
        inter_mask = (n_idx[:, None] > n_idx[None, :])[None, :, :]
        g_chunk = jnp.maximum(g_f ** C, 1e-12)
        inter_L = jnp.where(
            inter_mask,
            jnp.exp(jnp.log(g_chunk)[:, None, None] * n_diff[None, :, :]),
            0.0,
        )
        chunk_init = jnp.einsum("hmn,bhnd->bhmd", inter_L, chunk_ends)
        last_state_pad = g_chunk[None, :, None] * chunk_init[:, :, -1, :] + chunk_ends[:, :, -1, :]
    else:
        chunk_init = jnp.zeros((B, Hk, 1, Dg), dtype=jnp.float32)
        last_state_pad = chunk_ends[:, :, 0, :]

    strict_mask = (diff > 0.0)[None, :, :]
    intra_L = jnp.where(
        strict_mask,
        (1.0 - g_f[:, None, None]) * jnp.exp(log_g[:, None, None] * jnp.maximum(diff - 1.0, 0.0)[None, :, :]),
        0.0,
    )
    if use_bf16_mxu:
        intra_prev = jnp.einsum(
            "hij,bhnjd->bhnid",
            intra_L.astype(jnp.bfloat16),
            u_chunks.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
    else:
        intra_prev = jnp.einsum("hij,bhnjd->bhnid", intra_L, u_chunks)

    decay_in = jnp.exp(log_g[None, :, None, None, None] * idx[None, None, None, :, None])
    s_prev = (intra_prev + decay_in * chunk_init[:, :, :, None, :]).reshape(B, Hk, T_pad, Dg)[:, :, :T, :]
    if T_pad == T:
        last_state = last_state_pad
    else:
        last_state = g_f[None, :, None] * s_prev[:, :, T - 1, :] + (1.0 - g_f[None, :, None]) * u_f[:, :, T - 1, :]
    return s_prev, last_state


# ---------------------------------------------------------------------------
# 2. Initialization, Parameter Conversion & Derived Schedules
# ---------------------------------------------------------------------------


def init_jax_helical_gqa_params(cfg: JaxHelicalGQAConfig, key: jax.Array) -> Dict[str, jax.Array]:
    """Initialize parameters matching `HelicalStateGatedGQA` in `state_gated_rope/gqa_v21.py`."""
    k_qkvu, k_o = jax.random.split(key, 2)
    std = 0.02
    params: Dict[str, jax.Array] = {
        "w_qkvu": jax.random.normal(k_qkvu, (cfg.d_model, cfg.qkv_dim + cfg.u_dim), dtype=jnp.float32) * std,
        "w_o": jax.random.normal(k_o, (cfg.d_model, cfg.d_model), dtype=jnp.float32) * std,
    }
    Hk = cfg.n_kv_heads
    if cfg.clock_mode == "ema":
        init_gammas = jnp.linspace(cfg.max_gamma * 0.95, 0.25, Hk) if Hk > 1 else jnp.array([0.70], dtype=jnp.float32)
        g_scaled = jnp.clip(init_gammas / cfg.max_gamma, 1e-3, 1.0 - 1e-3)
        params["gamma_logit"] = jnp.log(g_scaled / (1.0 - g_scaled))

        target_kappa = math.atanh(0.65)
        params["alpha"] = jnp.full((Hk,), math.log(math.exp(target_kappa) - 1.0), dtype=jnp.float32)

        n_floored = Hk - cfg.n_zero_floor
        if n_floored > 0:
            if n_floored == 1:
                raw_eps = jnp.array([0.850 if Hk > 1 else 0.020], dtype=jnp.float32)
            else:
                disc = jnp.logspace(math.log10(0.005), math.log10(0.040), n_floored - 1, dtype=jnp.float32)
                raw_eps = jnp.concatenate([disc, jnp.array([0.850], dtype=jnp.float32)], axis=0)
            e_scaled = jnp.clip((raw_eps * min(1.0, cfg.max_eps)) / cfg.max_eps, 1e-4, 1.0 - 1e-4)
            params["eps_logit"] = jnp.log(e_scaled / (1.0 - e_scaled))
    elif cfg.clock_mode == "linear":
        nv = cfg.n_vault_groups
        if Hk == 1:
            ib = jnp.array([-4.5 if nv >= 1 else 0.0], dtype=jnp.float32)
        elif nv >= Hk:
            ib = jnp.linspace(-4.5, -3.5, Hk, dtype=jnp.float32)
        else:
            parts = []
            if nv == 1:
                parts.append(jnp.array([-4.5], dtype=jnp.float32))
            elif nv > 1:
                parts.append(jnp.linspace(-4.5, -3.5, nv, dtype=jnp.float32))
            n_mid = Hk - nv - 1
            if n_mid > 0:
                parts.append(jnp.linspace(-1.5, 0.0, n_mid, dtype=jnp.float32))
            parts.append(jnp.array([2.0], dtype=jnp.float32))
            ib = jnp.concatenate(parts, axis=0)
        params["gate_bias"] = ib
    else:
        params["gate_bias"] = jnp.linspace(1.5, 6.5, Hk, dtype=jnp.float32) if Hk > 1 else jnp.array([4.0], dtype=jnp.float32)

    if cfg.clock_mode != "fox":
        init_lams = (
            jnp.logspace(math.log10(0.0005), math.log10(0.05), Hk, dtype=jnp.float32)
            if Hk > 1
            else jnp.array([0.01], dtype=jnp.float32)
        )
        params["spiral_eta"] = jnp.log(jnp.expm1(init_lams))
    return params


def pytorch_helical_gqa_to_jax_params(pt_attn: Any) -> Tuple[JaxHelicalGQAConfig, Dict[str, jax.Array]]:
    """Convert a PyTorch `HelicalStateGatedGQA` instance into `(JaxHelicalGQAConfig, jax_params)`."""
    if hasattr(pt_attn, "rope_base"):
        inferred_base = float(pt_attn.rope_base)
    else:
        inv_f = pt_attn.inv_freq.detach().float().cpu().numpy()
        inv_f0 = inv_f[0] if inv_f.ndim == 2 else inv_f
        inferred_base = float((1.0 / float(inv_f0[1])) ** (128.0 / 2.0))
    cfg = JaxHelicalGQAConfig(
        d_model=int(pt_attn.d_model),
        n_heads=int(pt_attn.n_heads),
        n_kv_heads=int(pt_attn.n_kv_heads),
        d_gate=int(pt_attn.d_gate),
        rope_base=inferred_base,
        max_gamma=float(pt_attn.max_gamma),
        max_eps=float(pt_attn.max_eps),
        n_zero_floor_groups=(
            int(pt_attn.n_zero_floor)
            if str(pt_attn.clock_mode) == "ema"
            else int(getattr(pt_attn, "n_vault_groups", pt_attn.n_zero_floor))
        ),
        clock_mode=str(pt_attn.clock_mode),
        split_bf16=bool(pt_attn.split_bf16),
        enable_jacobian=bool(getattr(pt_attn, "enable_jacobian", False)),
        jacobian_eps=float(getattr(pt_attn, "jacobian_eps", 1e-4)),
        jacobian_beta=float(getattr(pt_attn, "jacobian_beta", 1.0)),
        jacobian_ruler_zero=bool(getattr(pt_attn, "jacobian_ruler_zero", True)),
    )
    # PyTorch nn.Linear stores weight as (out_features, in_features); transpose to (in, out)
    w_qkvu = jnp.asarray(pt_attn.qkvu.weight.detach().float().cpu().numpy().T)
    w_o = jnp.asarray(pt_attn.o_proj.weight.detach().float().cpu().numpy().T)
    params: Dict[str, jax.Array] = {"w_qkvu": w_qkvu, "w_o": w_o}
    for name in ("gamma_logit", "alpha", "eps_logit", "gate_bias", "spiral_eta"):
        p = getattr(pt_attn, name, None)
        if p is not None:
            params[name] = jnp.asarray(p.detach().float().cpu().numpy())
    if hasattr(pt_attn, "inv_freq"):
        pt_f = pt_attn.inv_freq.detach().float().cpu().numpy()
        default_f = np.asarray(_inv_freq_128(cfg.rope_base), dtype=np.float32)
        if pt_f.ndim == 2 or not np.allclose(pt_f, default_f, atol=1e-12, rtol=1e-5):
            # Frozen non-trainable rotary-frequency buffer (wrapped in stop_gradient during forward; exclude from optimizer weight decay)
            params["inv_freq"] = jnp.asarray(pt_f, dtype=jnp.float32)
    return cfg, params


def _inv_freq_128(rope_base: float) -> jax.Array:
    return 1.0 / (rope_base ** (jnp.arange(0, 128, 2, dtype=jnp.float32) / 128.0))


def _get_epsilons(cfg: JaxHelicalGQAConfig, params: Dict[str, jax.Array]) -> jax.Array:
    if cfg.clock_mode != "ema" or "eps_logit" not in params:
        return jnp.zeros((cfg.n_kv_heads,), dtype=jnp.float32)
    floored = cfg.max_eps * jax.nn.sigmoid(params["eps_logit"].astype(jnp.float32))
    if cfg.n_zero_floor > 0:
        return jnp.concatenate([jnp.zeros((cfg.n_zero_floor,), dtype=jnp.float32), floored], axis=0)
    return floored


def _get_lambdas(cfg: JaxHelicalGQAConfig, params: Dict[str, jax.Array]) -> jax.Array:
    if cfg.clock_mode == "fox":
        return jnp.ones((cfg.n_kv_heads,), dtype=jnp.float32)
    return jax.nn.softplus(params["spiral_eta"].astype(jnp.float32))


def _get_jacobian_betas(cfg: JaxHelicalGQAConfig) -> jax.Array:
    if not cfg.enable_jacobian or cfg.clock_mode == "fox":
        return jnp.zeros((cfg.n_kv_heads,), dtype=jnp.float32)
    betas = jnp.full((cfg.n_kv_heads,), float(cfg.jacobian_beta), dtype=jnp.float32)
    if cfg.jacobian_ruler_zero and cfg.n_kv_heads > 1:
        betas = betas.at[-1].set(0.0)
    return betas


# ---------------------------------------------------------------------------
# 3. Helical Clock, 124+4 Dekker Assembly, & SplashAttention / XLA Forward
# ---------------------------------------------------------------------------


def compute_jax_clock(
    cfg: JaxHelicalGQAConfig,
    params: Dict[str, jax.Array],
    u_raw: jax.Array,
    prev_state: Optional[jax.Array] = None,
) -> Tuple[jax.Array, Optional[jax.Array]]:
    """Compute `(g, last_ema_state)` where `g` has shape `(B, H_kv, T)` in `fp32`."""
    B, T, _ = u_raw.shape
    Hk = cfg.n_kv_heads
    if cfg.clock_mode == "linear":
        logits = jnp.swapaxes(u_raw.astype(jnp.float32), 1, 2) + params["gate_bias"].astype(jnp.float32)[None, :, None]
        return jax.nn.sigmoid(logits), None
    if cfg.clock_mode == "fox":
        logits = jnp.swapaxes(u_raw.astype(jnp.float32), 1, 2) + params["gate_bias"].astype(jnp.float32)[None, :, None]
        return jax.nn.softplus(-logits), None

    Dg = cfg.d_gate
    u = jnp.swapaxes(u_raw.reshape(B, T, Hk, Dg), 1, 2).astype(jnp.float32)
    u_norm = jnp.maximum(jnp.linalg.norm(u, ord=2, axis=-1, keepdims=True), 1e-8)
    u_f = u / u_norm
    gammas = cfg.max_gamma * jax.nn.sigmoid(params["gamma_logit"].astype(jnp.float32))

    if prev_state is not None and T == 1:
        cur = prev_state.astype(jnp.float32)
        s_prev = cur[:, :, None, :]
        last_state = gammas[None, :, None] * cur + (1.0 - gammas[None, :, None]) * u_f[:, :, 0, :]
    elif cfg.scan_backend == "associative":
        s_prev, last_state = jax_associative_ema_prev_scan(u_f, gammas, init_state=prev_state)
    else:
        use_mxu = (jax.default_backend() == "tpu") and (u_raw.dtype == jnp.bfloat16)
        s_zero, last_zero = jax_chunked_mxu_ema_prev_scan(u_f, gammas, use_bf16_mxu=use_mxu)
        if prev_state is None:
            s_prev, last_state = s_zero, last_zero
        else:
            t_idx = jnp.arange(T, dtype=jnp.float32)[None, None, :, None]
            log_g = jnp.log(jnp.clip(gammas, 1e-7, 1.0 - 1e-7))[None, :, None, None]
            init_f = prev_state.astype(jnp.float32)
            s_prev = s_zero + jnp.exp(log_g * t_idx) * init_f[:, :, None, :]
            last_state = last_zero + jnp.exp(jnp.squeeze(log_g, axis=-1) * float(T)) * init_f

    s_norm = s_prev * jax.lax.rsqrt(jnp.sum(s_prev * s_prev, axis=-1, keepdims=True) + 1e-6)
    novelty = jnp.clip(1.0 - jnp.sum(u_f * s_norm, axis=-1), 0.0, 2.0)
    kappas = jax.nn.softplus(params["alpha"].astype(jnp.float32))[None, :, None]
    tanh_v = jnp.tanh(kappas * novelty)
    eps = _get_epsilons(cfg, params)[None, :, None]
    g = eps + (1.0 - eps) * tanh_v
    return g, last_state


def assemble_dekker_124_4_qkv(
    cfg: JaxHelicalGQAConfig,
    qkv_part: jax.Array,
    clock_f32: jax.Array,
    lambdas_f32: jax.Array,
    inv_freq_f32: jax.Array,
    key_bias_f32: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Assemble `(Q, K, V)` as `(B, T, H, 128)` with 14-bit Dekker `124+4` tail and inverse-phase `V`."""
    B, T, _ = qkv_part.shape
    Hq, Hk = cfg.n_heads, cfg.n_kv_heads
    G = Hq // Hk
    dt = qkv_part.dtype
    rotary_on = cfg.clock_mode != "fox"
    eff_split = bool(cfg.split_bf16 and dt == jnp.bfloat16)

    q_end = 124 * Hq
    k_end = q_end + 124 * Hk
    q_raw = qkv_part[:, :, :q_end]
    k_raw = qkv_part[:, :, q_end:k_end]
    v_raw = qkv_part[:, :, k_end:]

    if rotary_on:
        f_bth = inv_freq_f32[None, None, None, :] if inv_freq_f32.ndim == 1 else inv_freq_f32[None, None, :, :]
        phi_64 = clock_f32.transpose(0, 2, 1)[:, :, :, None] * f_bth  # (B, T, Hk, 64)
        cos_kv = jnp.cos(phi_64)
        sin_kv = jnp.sin(phi_64)
        cos_q = jnp.repeat(cos_kv[:, :, :, :62], G, axis=2)
        sin_q = jnp.repeat(sin_kv[:, :, :, :62], G, axis=2)

        qc = q_raw.reshape(B, T, Hq, 62, 2).astype(jnp.float32)
        qy0 = (qc[..., 0] * cos_q - qc[..., 1] * sin_q) * Q_SCALE_124_TO_128
        qy1 = (qc[..., 0] * sin_q + qc[..., 1] * cos_q) * Q_SCALE_124_TO_128
        q_rot = jnp.stack([qy0, qy1], axis=-1).reshape(B, T, Hq, 124).astype(dt)

        kc = k_raw.reshape(B, T, Hk, 62, 2).astype(jnp.float32)
        ky0 = kc[..., 0] * cos_kv[:, :, :, :62] - kc[..., 1] * sin_kv[:, :, :, :62]
        ky1 = kc[..., 0] * sin_kv[:, :, :, :62] + kc[..., 1] * cos_kv[:, :, :, :62]
        k_rot = jnp.stack([ky0, ky1], axis=-1).reshape(B, T, Hk, 124).astype(dt)

        vc = v_raw.reshape(B, T, Hk, 64, 2).astype(jnp.float32)
        vy0 = vc[..., 0] * cos_kv + vc[..., 1] * sin_kv
        vy1 = -vc[..., 0] * sin_kv + vc[..., 1] * cos_kv
        v_rot = jnp.stack([vy0, vy1], axis=-1).reshape(B, T, Hk, 128).astype(dt)
    else:
        q_rot = (q_raw.reshape(B, T, Hq, 124).astype(jnp.float32) * Q_SCALE_124_TO_128).astype(dt)
        k_rot = k_raw.reshape(B, T, Hk, 124)
        v_rot = v_raw.reshape(B, T, Hk, 128)

    lam_c = (lambdas_f32[None, :, None] * clock_f32).transpose(0, 2, 1)  # (B, T, Hk)
    zq = lam_c * Z_SCALE_128
    zk = (lam_c + key_bias_f32.astype(jnp.float32).transpose(0, 2, 1)) * Z_SCALE_128 if key_bias_f32 is not None else zq
    if eff_split:
        zq_hi_v = zq.astype(jnp.bfloat16).astype(jnp.float32)
        zq_hi = zq + jax.lax.stop_gradient(zq_hi_v - zq)
        zq_lo = jax.lax.stop_gradient((zq - zq_hi_v).astype(jnp.bfloat16).astype(jnp.float32))
        zk_hi_v = zk.astype(jnp.bfloat16).astype(jnp.float32)
        zk_hi = zk + jax.lax.stop_gradient(zk_hi_v - zk)
        zk_lo = jax.lax.stop_gradient((zk - zk_hi_v).astype(jnp.bfloat16).astype(jnp.float32))
    else:
        zq_hi, zq_lo = zq, jnp.zeros_like(zq)
        zk_hi, zk_lo = zk, jnp.zeros_like(zk)

    s_t = jnp.full_like(zq_hi, S_BF16_ANCHOR)
    k_tail = jnp.stack([s_t, zk_hi, s_t, zk_lo], axis=-1).astype(dt)  # (B, T, Hk, 4)
    q_tail_kv = jnp.stack([-zq_hi, s_t, -zq_lo, s_t], axis=-1).astype(dt)
    q_tail = jnp.repeat(q_tail_kv, G, axis=2)  # (B, T, Hq, 4)

    q_128 = jnp.concatenate([q_rot, q_tail], axis=-1)
    k_128 = jnp.concatenate([k_rot, k_tail], axis=-1)
    return q_128, k_128, v_rot


def rotate_output_forward_128(
    attn_out_bthd: jax.Array,
    clock_f32: jax.Array,
    inv_freq_f32: jax.Array,
    n_heads: int,
    n_kv_heads: int,
) -> jax.Array:
    """Apply `R(+Phi_m)` to `(B, T, H_q, 128)` attention output and flatten to `(B, T, d_model)`."""
    B, T, Hq, _ = attn_out_bthd.shape
    G = Hq // n_kv_heads
    f_bth = inv_freq_f32[None, None, None, :] if inv_freq_f32.ndim == 1 else inv_freq_f32[None, None, :, :]
    phi_64 = clock_f32.transpose(0, 2, 1)[:, :, :, None] * f_bth
    cos_q = jnp.repeat(jnp.cos(phi_64), G, axis=2)
    sin_q = jnp.repeat(jnp.sin(phi_64), G, axis=2)

    xf = attn_out_bthd.reshape(B, T, Hq, 64, 2).astype(jnp.float32)
    y0 = xf[..., 0] * cos_q - xf[..., 1] * sin_q
    y1 = xf[..., 0] * sin_q + xf[..., 1] * cos_q
    return jnp.stack([y0, y1], axis=-1).reshape(B, T, Hq * 128).astype(attn_out_bthd.dtype)


def _run_shard_map(
    fn: Any,
    mesh: jax.sharding.Mesh,
    in_specs: Tuple[P, ...],
    out_specs: P,
) -> Any:
    """Compatibility wrapper across `jax.shard_map` (JAX >= 0.8) and `jax.experimental.shard_map.shard_map`."""
    top_smap = getattr(jax, "shard_map", None)
    if top_smap is not None:
        return top_smap(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)
    from jax.experimental.shard_map import shard_map as exp_smap

    return exp_smap(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False)


_SPLASH_KERNEL_CACHE: Dict[Tuple[int, int, int, bool, bool], Any] = {}


def _get_cached_splash_kernel(
    T_q: int,
    T_kv: int,
    n_heads_local: int,
    is_eval: bool = False,
    interpret: bool = False,
) -> Any:
    assert tpu_splash is not None
    key = (int(T_q), int(T_kv), int(n_heads_local), bool(is_eval), bool(interpret))
    cached_np = _SPLASH_KERNEL_CACHE.get(key)
    if cached_np is None:
        with jax.ensure_compile_time_eval():
            mask = tpu_splash.CausalMask(shape=(int(T_q), int(T_kv)))
            if is_eval:
                block_sizes = tpu_splash.BlockSizes(
                    block_q=128,
                    block_kv=128,
                    block_kv_compute=128,
                )
            else:
                block_sizes = tpu_splash.BlockSizes(
                    block_q=128,
                    block_kv=128,
                    block_kv_compute=128,
                    block_q_dkv=128,
                    block_kv_dkv=128,
                    block_kv_dkv_compute=128,
                    block_q_dq=128,
                    block_kv_dq=128,
                )
            raw_kernel = tpu_splash.make_splash_mha(
                tpu_splash.MultiHeadMask(masks=[mask] * int(n_heads_local)),
                head_shards=1,
                q_seq_shards=1,
                block_sizes=block_sizes,
                interpret=interpret,
            )
            cached_np = jax.tree_util.tree_map(
                lambda x: np.asarray(x) if isinstance(x, (jax.Array, np.ndarray)) else x,
                raw_kernel,
            )
        _SPLASH_KERNEL_CACHE[key] = cached_np
    return jax.tree_util.tree_map(
        lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x,
        cached_np,
    )


def tpu_splash_gqa_attention(
    q_bthd: jax.Array,
    k_bthd: jax.Array,
    v_bthd: jax.Array,
    mesh: Optional[jax.sharding.Mesh] = None,
    interpret: bool = False,
    is_eval: bool = False,
) -> jax.Array:
    """Execute Pallas `splash_attention` (`128`-aligned causal GQA/MQA), sharding across `('data', 'fsdp')` when multi-chip."""
    assert tpu_splash is not None
    B, T_q, Hq, D = q_bthd.shape
    T_kv = k_bthd.shape[1]
    Hk = k_bthd.shape[2]

    # SplashAttention requires Q pre-scaled by 1/sqrt(D)
    q_bhtd = (q_bthd.astype(jnp.float32) * (1.0 / math.sqrt(float(D)))).astype(q_bthd.dtype).transpose(0, 2, 1, 3)
    k_bhtd = k_bthd.transpose(0, 2, 1, 3)
    v_bhtd = v_bthd.transpose(0, 2, 1, 3)

    if mesh is not None and mesh.size > 1 and "data" in mesh.axis_names:
        data_size = int(mesh.shape["data"])
        fsdp_size = int(mesh.shape["fsdp"]) if "fsdp" in mesh.axis_names else 1
        data_axis = "data" if (data_size > 1 and B % data_size == 0) else None

        if fsdp_size > 1 and (Hq % fsdp_size == 0) and (Hk % fsdp_size == 0):
            hq_local = Hq // fsdp_size
            kernel = _get_cached_splash_kernel(T_q, T_kv, hq_local, is_eval=is_eval, interpret=interpret)
            spec_sh = P(data_axis, "fsdp", None, None)
            out_bhtd = _run_shard_map(
                lambda ql, kl, vl: jax.vmap(kernel)(ql, kl, vl),
                mesh=mesh,
                in_specs=(spec_sh, spec_sh, spec_sh),
                out_specs=spec_sh,
            )(q_bhtd, k_bhtd, v_bhtd)
            return out_bhtd.transpose(0, 2, 1, 3)

        if fsdp_size > 1 and (Hq % fsdp_size == 0) and (fsdp_size % Hk == 0):
            hq_local = Hq // fsdp_size
            chips_per_kv = fsdp_size // Hk
            kernel = _get_cached_splash_kernel(T_q, T_kv, hq_local, is_eval=is_eval, interpret=interpret)
            spec_q = P(data_axis, "fsdp", None, None)
            spec_kv = P(data_axis, None, None, None)

            def _local_gqa_splash(ql: jax.Array, k_rep: jax.Array, v_rep: jax.Array) -> jax.Array:
                hk_idx = jax.lax.axis_index("fsdp") // chips_per_kv
                k_sub = jax.lax.dynamic_slice_in_dim(k_rep, hk_idx, 1, axis=1)
                v_sub = jax.lax.dynamic_slice_in_dim(v_rep, hk_idx, 1, axis=1)
                return jax.vmap(kernel)(ql, k_sub, v_sub)

            out_bhtd = _run_shard_map(
                _local_gqa_splash,
                mesh=mesh,
                in_specs=(spec_q, spec_kv, spec_kv),
                out_specs=spec_q,
            )(q_bhtd, k_bhtd, v_bhtd)
            return out_bhtd.transpose(0, 2, 1, 3)

        kernel = _get_cached_splash_kernel(T_q, T_kv, Hq, is_eval=is_eval, interpret=interpret)
        spec_d = P(data_axis, None, None, None)
        out_bhtd = _run_shard_map(
            lambda ql, kl, vl: jax.vmap(kernel)(ql, kl, vl),
            mesh=mesh,
            in_specs=(spec_d, spec_d, spec_d),
            out_specs=spec_d,
        )(q_bhtd, k_bhtd, v_bhtd)
        return out_bhtd.transpose(0, 2, 1, 3)

    kernel = _get_cached_splash_kernel(T_q, T_kv, Hq, is_eval=is_eval, interpret=interpret)
    out_bhtd = jax.vmap(kernel)(q_bhtd, k_bhtd, v_bhtd)
    return out_bhtd.transpose(0, 2, 1, 3)


def _helical_dot_product_attention(
    cfg: JaxHelicalGQAConfig,
    q_bthd: jax.Array,
    k_bthd: jax.Array,
    v_bthd: jax.Array,
    is_causal: bool,
    mesh: Optional[jax.sharding.Mesh] = None,
    is_eval: bool = False,
) -> jax.Array:
    """Dispatch unmodified Pallas `splash_attention` on TPU (`128`-aligned causal) or XLA `dot_product_attention`."""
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


def jax_helical_gqa_forward(
    cfg: JaxHelicalGQAConfig,
    params: Dict[str, jax.Array],
    x: jax.Array,
    return_diagnostics: bool = False,
    mesh: Optional[jax.sharding.Mesh] = None,
    is_eval: bool = False,
) -> Tuple[jax.Array, Optional[Dict[str, jax.Array]]]:
    """Full causal forward pass for `x: (B, T, d_model)` matching `HelicalStateGatedGQA.forward`."""
    if cfg.split_bf16 and x.dtype == jnp.float16:
        raise ValueError("Dekker 124+4 helical coordinates require bf16 or fp32 (fp16 overflows above 65,504).")
    B, T, _ = x.shape
    w_qkvu = params["w_qkvu"].astype(x.dtype)
    w_o = params["w_o"].astype(x.dtype)
    proj_prec = jax.lax.Precision.HIGHEST if x.dtype == jnp.float32 else jax.lax.Precision.DEFAULT

    qkvu = jnp.matmul(x, w_qkvu, precision=proj_prec)
    qkv_part = qkvu[:, :, : cfg.qkv_dim]
    u_raw = qkvu[:, :, cfg.qkv_dim :]

    g, _ = compute_jax_clock(cfg, params, u_raw, prev_state=None)
    clock = jnp.cumsum(g, axis=-1)  # (B, H_kv, T) fp32
    lambdas = _get_lambdas(cfg, params)
    inv_freq = (
        jax.lax.stop_gradient(params["inv_freq"].astype(jnp.float32))
        if "inv_freq" in params
        else _inv_freq_128(cfg.rope_base)
    )

    key_bias = (
        _get_jacobian_betas(cfg)[None, :, None] * jnp.log(jnp.maximum(g, 0.0) + float(cfg.jacobian_eps))
        if (cfg.enable_jacobian and cfg.clock_mode != "fox")
        else None
    )
    q_128, k_128, v_128 = assemble_dekker_124_4_qkv(cfg, qkv_part, clock, lambdas, inv_freq, key_bias_f32=key_bias)
    attn_out = _helical_dot_product_attention(cfg, q_128, k_128, v_128, is_causal=True, mesh=mesh, is_eval=is_eval)

    if cfg.clock_mode != "fox":
        out_btd = rotate_output_forward_128(attn_out, clock, inv_freq, cfg.n_heads, cfg.n_kv_heads)
    else:
        out_btd = attn_out.reshape(B, T, cfg.d_model)

    y = jnp.matmul(out_btd, w_o, precision=proj_prec)
    diag = {"g": g, "clock": clock, "eps": _get_epsilons(cfg, params)} if return_diagnostics else None
    return y, diag


# ---------------------------------------------------------------------------
# 4. Immutable KV-Cache Prefill & O(1) `T = 1` Autoregressive Decode Step
# ---------------------------------------------------------------------------


def init_jax_helical_kv_cache(
    cfg: JaxHelicalGQAConfig,
    batch_size: int,
    max_seq_len: int,
    dtype: Any = jnp.bfloat16,
) -> Dict[str, jax.Array]:
    return {
        "k": jnp.zeros((batch_size, max_seq_len, cfg.n_kv_heads, 128), dtype=dtype),
        "v": jnp.zeros((batch_size, max_seq_len, cfg.n_kv_heads, 128), dtype=dtype),
        "ema": jnp.zeros((batch_size, cfg.n_kv_heads, cfg.d_gate), dtype=jnp.float32),
        "clock": jnp.zeros((batch_size, cfg.n_kv_heads), dtype=jnp.float32),
    }


def jax_helical_gqa_kv_step(
    cfg: JaxHelicalGQAConfig,
    params: Dict[str, jax.Array],
    x: jax.Array,
    cache: Dict[str, jax.Array],
    start_pos: int | jax.Array,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Immutable-KV prefill (`T >= 1`) or zero-recompilation `T == 1` decode step returning `(y, updated_cache)`.

    When `T == 1`, `start_pos` may be either a Python `int` or a traced 0D `jax.Array` scalar so a single
    `jax.jit`-compiled decode step executes across all positions `0 .. max_seq_len - 1` without XLA recompilation.
    """
    if cfg.split_bf16 and x.dtype == jnp.float16:
        raise ValueError("Dekker 124+4 helical coordinates require bf16 or fp32.")
    B, T, _ = x.shape
    max_len = cache["k"].shape[1]
    is_concrete_pos = isinstance(start_pos, (int, np.integer))
    if is_concrete_pos:
        sp_int = int(start_pos)
        if sp_int < 0 or sp_int + T > max_len:
            raise ValueError(f"KV-cache write range [{sp_int}, {sp_int + T}) exceeds max_seq_len={max_len}")
    elif T != 1:
        raise ValueError("Traced jax.Array `start_pos` is supported for `T == 1` decode steps; prefill (`T > 1`) requires Python int.")

    proj_prec = jax.lax.Precision.HIGHEST if x.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    qkvu = jnp.matmul(x, params["w_qkvu"].astype(x.dtype), precision=proj_prec)
    qkv_part = qkvu[:, :, : cfg.qkv_dim]
    u_raw = qkvu[:, :, cfg.qkv_dim :]

    prev_ema = None if (T > 1 and int(start_pos) == 0) else cache["ema"]
    g, new_ema = compute_jax_clock(cfg, params, u_raw, prev_state=prev_ema)
    clock_step = cache["clock"][:, :, None] + jnp.cumsum(g, axis=-1)
    inv_freq = (
        jax.lax.stop_gradient(params["inv_freq"].astype(jnp.float32))
        if "inv_freq" in params
        else _inv_freq_128(cfg.rope_base)
    )
    lambdas = _get_lambdas(cfg, params)

    key_bias = (
        _get_jacobian_betas(cfg)[None, :, None] * jnp.log(jnp.maximum(g, 0.0) + float(cfg.jacobian_eps))
        if (cfg.enable_jacobian and cfg.clock_mode != "fox")
        else None
    )
    q_128, k_128, v_128 = assemble_dekker_124_4_qkv(cfg, qkv_part, clock_step, lambdas, inv_freq, key_bias_f32=key_bias)
    pos_idx = int(start_pos) if (is_concrete_pos and T > 1) else jnp.asarray(start_pos, dtype=jnp.int32)
    new_k = jax.lax.dynamic_update_slice(cache["k"], k_128, (0, pos_idx, 0, 0))
    new_v = jax.lax.dynamic_update_slice(cache["v"], v_128, (0, pos_idx, 0, 0))

    if T == 1:
        k_idx = jnp.arange(max_len, dtype=jnp.int32)
        valid = k_idx <= pos_idx
        valid_4d = valid[None, :, None, None]
        k_safe = jnp.where(valid_4d, new_k, jnp.zeros((), dtype=new_k.dtype))
        v_safe = jnp.where(valid_4d, new_v, jnp.zeros((), dtype=new_v.dtype))
        attn_out = jax.nn.dot_product_attention(q_128, k_safe, v_safe, mask=valid[None, None, None, :], is_causal=False)
    else:
        sp_int = int(start_pos)
        end_pos = sp_int + T
        k_win = new_k[:, :end_pos, :, :]
        v_win = new_v[:, :end_pos, :, :]
        if sp_int == 0:
            attn_out = jax.nn.dot_product_attention(q_128, k_win, v_win, is_causal=True)
        else:
            q_idx = jnp.arange(sp_int, end_pos)[:, None]
            k_idx = jnp.arange(0, end_pos)[None, :]
            mask = (k_idx <= q_idx)[None, None, :, :]
            attn_out = jax.nn.dot_product_attention(q_128, k_win, v_win, mask=mask, is_causal=False)

    if cfg.clock_mode != "fox":
        out_btd = rotate_output_forward_128(attn_out, clock_step, inv_freq, cfg.n_heads, cfg.n_kv_heads)
    else:
        out_btd = attn_out.reshape(B, T, cfg.d_model)

    y = jnp.matmul(out_btd, params["w_o"].astype(x.dtype), precision=proj_prec)
    new_cache = {
        "k": new_k,
        "v": new_v,
        "ema": cache["ema"] if new_ema is None else new_ema,
        "clock": clock_step[:, :, -1],
    }
    return y, new_cache


def jax_helical_gqa_decode_step(
    cfg: JaxHelicalGQAConfig,
    params: Dict[str, jax.Array],
    x_step: jax.Array,
    cache: Dict[str, jax.Array],
    pos: int | jax.Array,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Static-shape `O(1)` `T = 1` autoregressive decode step safe for `jax.jit` / `jax.lax.fori_loop` without recompilation."""
    if x_step.shape[1] != 1:
        raise ValueError(f"jax_helical_gqa_decode_step expects T == 1, got shape {x_step.shape}")
    return jax_helical_gqa_kv_step(cfg, params, x_step, cache, pos)


def create_tpu_fsdp_mesh(fsdp_axis_size: Optional[int] = None) -> jax.sharding.Mesh:
    """Create a 2D `('data', 'fsdp')` XLA device mesh across a TPU `v5e-64` / `v4-64` pod slice."""
    devs = jax.devices()
    n = len(devs)
    fsdp = fsdp_axis_size if fsdp_axis_size is not None else min(n, 8)
    if n % fsdp != 0:
        fsdp = 1
    grid = np.asarray(devs).reshape(n // fsdp, fsdp)
    return jax.sharding.Mesh(grid, ("data", "fsdp"))
