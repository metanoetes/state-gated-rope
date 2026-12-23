"""State-Gated RoPE core layers, associative parallel EMA scan, and control arms."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def parallel_ema_scan(u: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) Kogge-Stone associative parallel prefix scan for causal linear EMA.

    Computes S_t = gamma * S_{t-1} + (1 - gamma) * u_t with S_{-1} = 0.

    Args:
        u: (B, H, T, D) projected input vectors.
        gamma: (1, H, 1, 1) decay factor in (0, 1).

    Returns:
        s: (B, H, T, D) causal EMA states S_0 .. S_{T-1}.
    """
    T = u.shape[2]
    s = (1.0 - gamma) * u
    a = gamma.expand(u.shape[0], u.shape[1], T, 1)

    step = 1
    while step < T:
        s_prev = s[:, :, :-step, :]
        a_prev = a[:, :, :-step, :]
        s_hi = a[:, :, step:, :] * s_prev + s[:, :, step:, :]
        a_hi = a[:, :, step:, :] * a_prev
        s = torch.cat([s[:, :, :step, :], s_hi], dim=2)
        a = torch.cat([a[:, :, :step, :], a_hi], dim=2)
        step <<= 1
    return s


def sequential_ema_reference(u: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """O(T) step-by-step reference implementation for unit-testing parallel_ema_scan."""
    B, H, T, D = u.shape
    s_prev = torch.zeros(B, H, D, dtype=u.dtype, device=u.device)
    g = gamma.squeeze(-1).squeeze(0)  # (H,) -> reshape (1, H, 1)
    g = g.view(1, H, 1)
    outs = []
    for t in range(T):
        s_prev = g * s_prev + (1.0 - g) * u[:, :, t, :]
        outs.append(s_prev)
    return torch.stack(outs, dim=2)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D planar rotations R(phi) across paired last-dimension channels.

    R(phi) [x0, x1]^T = [x0 cos - x1 sin, x0 sin + x1 cos]^T.

    Args:
        x: (B, H, T, D) where D is even.
        cos: (..., T, D // 2) broadcastable to (B, H, T, D // 2).
        sin: (..., T, D // 2) broadcastable to (B, H, T, D // 2).
    """
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


class EMANoveltyGate(nn.Module):
    """Per-head causal EMA cosine-novelty gate producing g_t in [0, 1) and exact log(1 - g_t)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_gate: Optional[int] = None,
        max_gamma: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_gate = d_gate or (d_model // n_heads)
        self.max_gamma = max_gamma
        self.u_proj = nn.Linear(d_model, n_heads * self.d_gate, bias=False)

        # Span fast single-token stutter horizons (gamma=0.20) up to multi-token motif horizons
        hi = min(0.88, max_gamma * 0.92) if max_gamma < 1.0 else 0.88
        if n_heads == 1:
            init_gammas = torch.tensor([0.5])
        else:
            init_gammas = torch.linspace(0.20, hi, steps=n_heads)
        scaled_init = (init_gammas / max_gamma).clamp(1e-3, 1.0 - 1e-3)
        init_logits = torch.log(scaled_init / (1.0 - scaled_init))
        self.gamma_logit = nn.Parameter(init_logits)

        # Initialize kappa = softplus(alpha) so orthogonal novelty (1 - cos = 1) gives g_t ~ 0.60
        target_kappa = math.atanh(0.60)  # ~0.6931
        init_alpha = math.log(math.exp(target_kappa) - 1.0)
        self.alpha = nn.Parameter(torch.full((n_heads,), init_alpha))

    def get_gammas(self) -> torch.Tensor:
        return self.max_gamma * torch.sigmoid(self.gamma_logit)

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-token gate ticks g_t, exact log(1 - g_t), and final EMA state."""
        B, T, _ = x.shape
        u = self.u_proj(x).view(B, T, self.n_heads, self.d_gate).transpose(1, 2)  # (B, H, T, D_g)
        u = F.normalize(u, p=2.0, dim=-1, eps=1e-8)

        gamma = self.get_gammas().view(1, self.n_heads, 1, 1)

        if prev_state is None and T <= 1024:
            # Exact BLAS matmul evaluation of S_{t-1} = sum_{tau < t} (1-gamma)*gamma^(t-1-tau) u_tau
            # Mathematically identical to parallel_ema_scan (<3e-7 float32 diff) without Python cat copies
            idx = torch.arange(T, device=u.device)
            dt = (idx.view(T, 1) - 1 - idx.view(1, T)).to(u.dtype)
            strict_lower = (idx.view(T, 1) > idx.view(1, T)).view(1, 1, T, T)
            log_g = torch.log(gamma.clamp(min=1e-7))
            w = torch.where(
                strict_lower,
                (1.0 - gamma) * torch.exp(log_g * dt.clamp(min=0.0).view(1, 1, T, T)),
                torch.zeros(1, self.n_heads, T, T, dtype=u.dtype, device=u.device),
            )
            s_prev = torch.matmul(w, u)  # (B, H, T, D_g)
            # Last state S_{T-1}
            dt_last = (T - 1 - idx).to(u.dtype).view(1, 1, T, 1)
            w_last = (1.0 - gamma) * torch.exp(log_g * dt_last)
            last_state = (w_last * u).sum(dim=2)
        elif prev_state is None:
            s = parallel_ema_scan(u, gamma)  # (B, H, T, D_g)
            zero_s = torch.zeros(B, self.n_heads, 1, self.d_gate, dtype=u.dtype, device=u.device)
            s_prev = torch.cat([zero_s, s[:, :, :-1, :]], dim=2)
            last_state = s[:, :, -1, :]
        else:
            g_step = gamma.squeeze(-1)  # (1, H, 1)
            cur = prev_state
            s_prevs = []
            s_outs = []
            for t in range(T):
                s_prevs.append(cur)
                cur = g_step * cur + (1.0 - g_step) * u[:, :, t, :]
                s_outs.append(cur)
            s_prev = torch.stack(s_prevs, dim=2)
            s = torch.stack(s_outs, dim=2)
            last_state = s[:, :, -1, :]

        cos_sim = F.cosine_similarity(u, s_prev, dim=-1, eps=1e-8)
        novelty = (1.0 - cos_sim).clamp(min=0.0, max=2.0)

        kappa = F.softplus(self.alpha).view(1, self.n_heads, 1)
        scaled = kappa * novelty
        g = torch.tanh(scaled)
        log_one_minus_g = math.log(2.0) - F.softplus(2.0 * scaled)
        return g, log_one_minus_g, last_state


class GramSubspaceGate(nn.Module):
    """Per-head O(log T) causal Gram subspace EMA gate freezing on k-token loops (a b a b ...).

    Maintains M_t = gamma * M_{t-1} + (1 - gamma) * u_t u_t^T in R^{d_gate x d_gate} via the
    exact associative parallel scan over flattened outer products (O(log T) depth, O(1) inference).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_gate: int = 12,
        max_gamma: float = 0.88,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_gate = d_gate
        self.max_gamma = max_gamma
        self.u_proj = nn.Linear(d_model, n_heads * d_gate, bias=False)

        if n_heads == 1:
            init_gammas = torch.tensor([0.55])
            init_taus = torch.tensor([2.2])
        else:
            # Span fast 1-token stutter up to 2-3 token motif horizons
            init_gammas = torch.linspace(0.25, 0.80, steps=n_heads)
            # Resonance multipliers: 1.1 freezes 1-token repeats; 2.2-3.1 freezes 2- and 3-token loops
            # while random vectors in R^12 have E[r_t] = 1/12 = 0.083 -> 1 - 3.1 * 0.083 = 0.74 > 0!
            init_taus = torch.linspace(1.15, 3.05, steps=n_heads)

        scaled_init = (init_gammas / max_gamma).clamp(1e-3, 1.0 - 1e-3)
        self.gamma_logit = nn.Parameter(torch.log(scaled_init / (1.0 - scaled_init)))
        self.tau_param = nn.Parameter(torch.log(torch.expm1(init_taus - 0.5)))

        target_kappa = math.atanh(0.65)
        init_alpha = math.log(math.exp(target_kappa) - 1.0)
        self.alpha = nn.Parameter(torch.full((n_heads,), init_alpha))

    def get_gammas(self) -> torch.Tensor:
        return self.max_gamma * torch.sigmoid(self.gamma_logit)

    def get_taus(self) -> torch.Tensor:
        return 0.5 + F.softplus(self.tau_param)

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        H, Dg = self.n_heads, self.d_gate
        u = self.u_proj(x).view(B, T, H, Dg).transpose(1, 2)  # (B, H, T, Dg)
        u = F.normalize(u, p=2.0, dim=-1, eps=1e-8)

        gamma = self.get_gammas().view(1, H, 1, 1)

        if prev_state is None and T <= 1024:
            # Exact BLAS identity: u_t^T M_{t-1} u_t = sum_{tau < t} (1-gamma)*gamma^(t-1-tau) (u_t^T u_tau)^2
            # Avoids materializing 144-channel cat copies; matches parallel_ema_scan to <3e-7 float32
            idx = torch.arange(T, device=u.device)
            dt = (idx.view(T, 1) - 1 - idx.view(1, T)).to(u.dtype)
            strict_lower = (idx.view(T, 1) > idx.view(1, T)).view(1, 1, T, T)
            log_g = torch.log(gamma.clamp(min=1e-7))
            w = torch.where(
                strict_lower,
                (1.0 - gamma) * torch.exp(log_g * dt.clamp(min=0.0).view(1, 1, T, T)),
                torch.zeros(1, H, T, T, dtype=u.dtype, device=u.device),
            )
            dots2 = torch.matmul(u, u.transpose(-1, -2)).square()  # (B, H, T, T)
            quad = (dots2 * w).sum(dim=-1)  # (B, H, T)
            trace = w.sum(dim=-1).expand_as(quad)
            uu_last_w = (1.0 - gamma) * torch.exp(log_g * (T - 1 - idx).to(u.dtype).view(1, 1, T, 1))
            uu = (u.unsqueeze(-1) * u.unsqueeze(-2)).reshape(B, H, T, Dg * Dg)
            last_state = (uu_last_w * uu).sum(dim=2)
        elif prev_state is None:
            uu = (u.unsqueeze(-1) * u.unsqueeze(-2)).reshape(B, H, T, Dg * Dg)
            m_flat = parallel_ema_scan(uu, gamma)  # (B, H, T, Dg^2)
            zero_m = torch.zeros(B, H, 1, Dg * Dg, dtype=u.dtype, device=u.device)
            m_prev_flat = torch.cat([zero_m, m_flat[:, :, :-1, :]], dim=2)
            quad = (uu * m_prev_flat).sum(dim=-1)
            m_prev_mat = m_prev_flat.view(B, H, T, Dg, Dg)
            trace = m_prev_mat.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            last_state = m_flat[:, :, -1, :]
        else:
            uu = (u.unsqueeze(-1) * u.unsqueeze(-2)).reshape(B, H, T, Dg * Dg)
            g_step = gamma.squeeze(-1)  # (1, H, 1)
            cur = prev_state
            m_prevs = []
            m_outs = []
            for t in range(T):
                m_prevs.append(cur)
                cur = g_step * cur + (1.0 - g_step) * uu[:, :, t, :]
                m_outs.append(cur)
            m_prev_flat = torch.stack(m_prevs, dim=2)
            m_flat = torch.stack(m_outs, dim=2)
            quad = (uu * m_prev_flat).sum(dim=-1)
            m_prev_mat = m_prev_flat.view(B, H, T, Dg, Dg)
            trace = m_prev_mat.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            last_state = m_flat[:, :, -1, :]

        # When t == 0, trace == 0 -> resonance == 0.0 -> novelty == 1.0
        resonance = torch.where(trace > 1e-7, quad / trace.clamp(min=1e-7), torch.zeros_like(quad))

        taus = self.get_taus().view(1, H, 1)
        novelty = F.relu(1.0 - taus * resonance)

        kappa = F.softplus(self.alpha).view(1, H, 1)
        scaled = kappa * novelty
        g = torch.tanh(scaled)
        log_one_minus_g = math.log(2.0) - F.softplus(2.0 * scaled)
        return g, log_one_minus_g, last_state


def flash_spiral_sdpa(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    clock: torch.Tensor,
    lambdas: torch.Tensor,
) -> torch.Tensor:
    """100% unmodified is_causal=True SDPA with exact -lambda_h * (C_m - C_n) spiral damping.

    Augments Q and K with 2 non-rotary clock channels so:
        <q'_m, k'_n> / sqrt(D + 2) == <q_rot_m, k_rot_n> / sqrt(D) - lambda_h * (C_m - C_n)
    with zero O(T^2) attention mask allocation and strict causality.
    """
    B, H, T, D = q_rot.shape
    D_aug = D + 2
    scale_fix = math.sqrt(D_aug / D)
    s = D_aug ** 0.25  # s^2 / sqrt(D_aug) == 1.0

    lam = lambdas.view(1, H, 1, 1)  # (1, H, 1, 1)
    c = clock.unsqueeze(-1)         # (B, H, T, 1)
    ones = torch.full_like(c, s)

    q_aug = torch.cat([q_rot * scale_fix, -lam * c * s, ones], dim=-1)
    k_aug = torch.cat([k_rot, ones, lam * c * s], dim=-1)
    v_pad = F.pad(v_rot, (0, 2), value=0.0)

    out_aug = F.scaled_dot_product_attention(q_aug, k_aug, v_pad, is_causal=True)
    return out_aug[..., :D]


class CausalAttentionArm(nn.Module):
    """Unified causal multi-head self-attention supporting all v1 and v2 experimental arms."""

    VALID_ARMS = (
        "standard_rope",
        "standard_rope_qkv",
        "unary_gated_qk",
        "scalar_forget",
        "state_gated_qk",
        "state_gated_qkv",
        "v2_spiral_qkv",
        "v2_gram_qkv",
        "v2_full_qkv",
    )

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        arm: str,
        rope_base: float = 500.0,
    ) -> None:
        super().__init__()
        if arm not in self.VALID_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {self.VALID_ARMS}")
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert self.d_head % 2 == 0, "d_head must be even for planar 2D rotations"
        self.arm = arm
        self.rope_base = rope_base

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        if arm in ("state_gated_qk", "state_gated_qkv", "scalar_forget"):
            self.ema_gate = EMANoveltyGate(d_model, n_heads, d_gate=self.d_head, max_gamma=1.0)
        elif arm == "v2_spiral_qkv":
            self.ema_gate = EMANoveltyGate(d_model, n_heads, d_gate=self.d_head, max_gamma=0.88)
        elif arm in ("v2_gram_qkv", "v2_full_qkv"):
            self.gram_gate = GramSubspaceGate(d_model, n_heads, d_gate=12, max_gamma=0.88)
        elif arm == "unary_gated_qk":
            self.unary_gate = nn.Linear(d_model, n_heads, bias=True)

        if arm == "scalar_forget":
            # Multi-timescale geometric decay rates across heads (short to long retention horizons)
            init_lambdas = torch.logspace(math.log10(0.08), math.log10(1.60), steps=n_heads)
            init_eta = torch.log(torch.expm1(init_lambdas))
            self.forget_eta = nn.Parameter(init_eta)
        elif arm in ("v2_spiral_qkv", "v2_full_qkv"):
            # Gentle anti-aliasing spiral slopes: preserve local bandpass offsets while breaking 2*pi lap aliasing
            init_lambdas = torch.logspace(math.log10(0.008), math.log10(0.12), steps=n_heads)
            init_eta = torch.log(torch.expm1(init_lambdas))
            self.spiral_eta = nn.Parameter(init_eta)

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, d_head)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        diag: Optional[Dict[str, torch.Tensor]] = {} if return_diagnostics else None

        if self.arm in ("standard_rope", "standard_rope_qkv"):
            pos = torch.arange(T, device=x.device, dtype=x.dtype).view(1, 1, T, 1)
            angles = pos * self.inv_freq.view(1, 1, 1, -1)  # (1, 1, T, d_head/2)
            cos = torch.cos(angles)
            sin = torch.sin(angles)
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
            if self.arm == "standard_rope_qkv":
                v_rot = apply_rotary(v, cos, -sin)
                attn_out = F.scaled_dot_product_attention(q, k, v_rot, is_causal=True)
                attn_out = apply_rotary(attn_out, cos, sin)
            else:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if diag is not None:
                diag["clock"] = pos.squeeze(-1).expand(B, self.n_heads, T)

        elif self.arm == "unary_gated_qk":
            g = torch.sigmoid(self.unary_gate(x)).transpose(1, 2)  # (B, H, T)
            clock = torch.cumsum(g, dim=-1)  # (B, H, T)
            angles = clock.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
            cos = torch.cos(angles)
            sin = torch.sin(angles)
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if diag is not None:
                diag["g"] = g.detach()
                diag["clock"] = clock.detach()

        elif self.arm in ("state_gated_qk", "state_gated_qkv", "v2_spiral_qkv", "v2_gram_qkv", "v2_full_qkv"):
            gate_mod = self.gram_gate if self.arm in ("v2_gram_qkv", "v2_full_qkv") else self.ema_gate
            g, _, _ = gate_mod(x)  # (B, H, T)
            clock = torch.cumsum(g, dim=-1)  # (B, H, T)
            angles = clock.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
            cos = torch.cos(angles)
            sin = torch.sin(angles)
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
            if self.arm == "state_gated_qk":
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            elif self.arm in ("state_gated_qkv", "v2_gram_qkv"):
                v_rot = apply_rotary(v, cos, -sin)
                attn_out = F.scaled_dot_product_attention(q, k, v_rot, is_causal=True)
                attn_out = apply_rotary(attn_out, cos, sin)
            else:
                # v2_spiral_qkv and v2_full_qkv: 100% unmodified is_causal=True SDPA with 2-channel spiral damping
                v_rot = apply_rotary(v, cos, -sin)
                lambdas = F.softplus(self.spiral_eta)
                attn_out = flash_spiral_sdpa(q, k, v_rot, clock, lambdas)
                attn_out = apply_rotary(attn_out, cos, sin)
            if diag is not None:
                diag["g"] = g.detach()
                diag["clock"] = clock.detach()
                if hasattr(self, "spiral_eta"):
                    diag["spiral_lambdas"] = F.softplus(self.spiral_eta).detach()

        elif self.arm == "scalar_forget":
            g, log_one_minus_g, _ = self.ema_gate(x)  # (B, H, T)
            cum_log = torch.cumsum(log_one_minus_g, dim=-1)  # (B, H, T) <= 0
            lambdas = F.softplus(self.forget_eta).view(1, self.n_heads, 1, 1)
            diff = lambdas * (cum_log.unsqueeze(-1) - cum_log.unsqueeze(-2))  # (B, H, T, T)
            causal_mask = torch.triu(
                torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1
            )
            attn_bias = diff.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, is_causal=False)
            if diag is not None:
                diag["g"] = g.detach()
                diag["cum_log_decay"] = cum_log.detach()
                diag["lambdas"] = lambdas.squeeze().detach()

        out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))
        return out, diag
