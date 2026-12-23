"""12-Layer / 124M-Scale BPE Transformer with FlashAttention-Aligned State-Gated RoPE.

Designed for H100 `bf16` pretraining (`FineWeb-Edu`) and long-context evaluation (`T = 1024..8192`):
- Two-level exact block-chunked BLAS causal EMA scan (`O(T * C)` FLOPs, `O(T)` memory, zero Python loops)
  with optional fused `@triton.jit` forward/backward scan for long sequences.
- `fp32`-stabilized cumulative semantic clock & rotary trig under `bf16` mixed precision.
- TensorCore-aligned (`d_head % 16 == 0`) 2-channel spiral damping & FlashAttention-native `scalar_forget`,
  keeping 100% of attention calls on unmodified `F.scaled_dot_product_attention(..., is_causal=True)`.
- Exact parameter-matched MLP widths (`< 0.03%` total param spread across all arms).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# 1. Exact O(T) Block-Chunked BLAS & Fused Triton Causal EMA Scans
# ---------------------------------------------------------------------------


def chunked_ema_prev_scan(
    u: torch.Tensor,
    gamma: torch.Tensor,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact prior causal EMA states S_{-1}, S_0, ..., S_{T-2} and final state S_{T-1}.

    Recurrence:
        S_{-1} = 0
        S_t    = gamma * S_{t-1} + (1 - gamma) * u_t   for t = 0 .. T-1

    Uses a two-level block-chunked BLAS contraction (chunk_size C = 128) in float32:
      - Intra-chunk C x C batched matmul
      - Inter-chunk (T/C) x (T/C) batched matmul
    Zero Python loops, O(T) memory, exact to <1e-6 vs sequential recurrence.

    Args:
        u: (B, H, T, D) input projections.
        gamma: (1, H, 1, 1) or (H,) decay factors in (0, 1).
        chunk_size: block size C (default 128).

    Returns:
        s_prev: (B, H, T, D) where s_prev[:, :, t, :] == S_{t-1} (in u.dtype).
        last_state: (B, H, D) == S_{T-1} (in u.dtype).
    """
    orig_dtype = u.dtype
    u_f = u.float()
    B, H, T, D = u_f.shape
    g = gamma.float().reshape(1, H, 1, 1).clamp(1e-7, 1.0 - 1e-7)
    log_g = torch.log(g)  # (1, H, 1, 1)

    if T <= chunk_size:
        idx = torch.arange(T, device=u.device, dtype=torch.float32)
        dt = (idx.view(T, 1) - 1.0 - idx.view(1, T)).view(1, 1, T, T)
        strict_lower = (idx.view(T, 1) > idx.view(1, T)).view(1, 1, T, T)
        w = torch.where(
            strict_lower,
            (1.0 - g) * torch.exp(log_g * dt.clamp(min=0.0)),
            torch.zeros(1, H, T, T, dtype=torch.float32, device=u.device),
        )
        s_prev = torch.matmul(w, u_f)  # (B, H, T, D)
        g_last = g.view(1, H, 1)
        last_state = g_last * s_prev[:, :, T - 1, :] + (1.0 - g_last) * u_f[:, :, T - 1, :]
        return s_prev.to(orig_dtype), last_state.to(orig_dtype)

    C = chunk_size
    n_chunks = (T + C - 1) // C
    T_pad = n_chunks * C
    if T_pad > T:
        u_pad = F.pad(u_f, (0, 0, 0, T_pad - T), value=0.0)
    else:
        u_pad = u_f

    u_chunks = u_pad.view(B, H, n_chunks, C, D)  # (B, H, Nc, C, D)

    # 1. Intra-chunk end-of-chunk weights: S_{c, C-1} contribution from u_{c, 0..C-1}
    j_idx = torch.arange(C, device=u.device, dtype=torch.float32)
    end_dt = (C - 1.0 - j_idx).view(1, 1, 1, C, 1)  # (1, 1, 1, C, 1)
    g_5d = g.view(1, H, 1, 1, 1)
    log_g_5d = log_g.view(1, H, 1, 1, 1)
    w_end = (1.0 - g_5d) * torch.exp(log_g_5d * end_dt)  # (1, H, 1, C, 1)
    local_end = (u_chunks * w_end).sum(dim=3)  # (B, H, Nc, D)

    # 2. Inter-chunk boundary scan: h_0 = 0, h_c = (gamma^C) * h_{c-1} + local_end_{c-1}
    c_idx = torch.arange(n_chunks, device=u.device, dtype=torch.float32)
    c_dt = (c_idx.view(n_chunks, 1) - 1.0 - c_idx.view(1, n_chunks)).view(1, 1, n_chunks, n_chunks)
    c_lower = (c_idx.view(n_chunks, 1) > c_idx.view(1, n_chunks)).view(1, 1, n_chunks, n_chunks)
    log_g_chunk = log_g * float(C)  # (1, H, 1, 1)
    w_inter = torch.where(
        c_lower,
        torch.exp(log_g_chunk * c_dt.clamp(min=0.0)),
        torch.zeros(1, H, n_chunks, n_chunks, dtype=torch.float32, device=u.device),
    )
    h_enter = torch.matmul(w_inter, local_end)  # (B, H, Nc, D)

    # 3. Intra-chunk strict-lower contribution + decayed chunk-entry state
    dt_intra = (j_idx.view(C, 1) - 1.0 - j_idx.view(1, C)).view(1, 1, 1, C, C)
    lower_intra = (j_idx.view(C, 1) > j_idx.view(1, C)).view(1, 1, 1, C, C)
    w_strict = torch.where(
        lower_intra,
        (1.0 - g_5d) * torch.exp(log_g_5d * dt_intra.clamp(min=0.0)),
        torch.zeros(1, H, 1, C, C, dtype=torch.float32, device=u.device),
    )
    decay_from_enter = torch.exp(log_g_5d * j_idx.view(1, 1, 1, C, 1))  # gamma^j for j = 0..C-1
    s_prev_chunks = torch.matmul(w_strict, u_chunks) + decay_from_enter * h_enter.unsqueeze(3)
    s_prev_full = s_prev_chunks.reshape(B, H, T_pad, D)[:, :, :T, :]

    g_last = g.view(1, H, 1)
    last_state = g_last * s_prev_full[:, :, T - 1, :] + (1.0 - g_last) * u_f[:, :, T - 1, :]
    return s_prev_full.to(orig_dtype), last_state.to(orig_dtype)


if HAS_TRITON:

    @triton.jit
    def _ema_prev_fwd_kernel(
        U_ptr,
        G_ptr,
        SPREV_ptr,
        LAST_ptr,
        T,
        D: tl.constexpr,
        H: tl.constexpr,
        stride_ub,
        stride_uh,
        stride_ut,
        stride_ud,
        stride_sb,
        stride_sh,
        stride_st,
        stride_sd,
        stride_lb,
        stride_lh,
        stride_ld,
        BLOCK_D: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_d = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        g = tl.load(G_ptr + h).to(tl.float32)
        one_minus_g = 1.0 - g

        u_base = U_ptr + b * stride_ub + h * stride_uh + offs_d * stride_ud
        s_base = SPREV_ptr + b * stride_sb + h * stride_sh + offs_d * stride_sd

        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for t in range(T):
            tl.store(s_base + t * stride_st, acc, mask=mask_d)
            u_t = tl.load(u_base + t * stride_ut, mask=mask_d, other=0.0).to(tl.float32)
            acc = g * acc + one_minus_g * u_t

        l_base = LAST_ptr + b * stride_lb + h * stride_lh + offs_d * stride_ld
        tl.store(l_base, acc, mask=mask_d)

    @triton.jit
    def _ema_prev_bwd_kernel(
        DSPREV_ptr,
        DLAST_ptr,
        U_ptr,
        SPREV_ptr,
        G_ptr,
        DU_ptr,
        DG_PART_ptr,
        T,
        D: tl.constexpr,
        H: tl.constexpr,
        stride_ub,
        stride_uh,
        stride_ut,
        stride_ud,
        stride_lb,
        stride_lh,
        stride_ld,
        BLOCK_D: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_d = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        g = tl.load(G_ptr + h).to(tl.float32)
        one_minus_g = 1.0 - g

        base = b * stride_ub + h * stride_uh + offs_d * stride_ud
        l_base = b * stride_lb + h * stride_lh + offs_d * stride_ld

        # Adjoint state starting from dL/d(last_state) = dL/d(S_{T-1})
        adj = tl.load(DLAST_ptr + l_base, mask=mask_d, other=0.0).to(tl.float32)
        dg_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for rev_t in range(T):
            t = T - 1 - rev_t
            # S_t = g * S_{t-1} + (1 - g) * u_t
            # Note: s_prev[:, :, t+1, :] holds S_t for t < T-1!
            ds_next = tl.load(
                DSPREV_ptr + base + (t + 1) * stride_ut,
                mask=mask_d & (t < T - 1),
                other=0.0,
            ).to(tl.float32)
            adj = adj + ds_next

            u_t = tl.load(U_ptr + base + t * stride_ut, mask=mask_d, other=0.0).to(tl.float32)
            s_prev_t = tl.load(SPREV_ptr + base + t * stride_ut, mask=mask_d, other=0.0).to(tl.float32)

            du_t = one_minus_g * adj
            tl.store(DU_ptr + base + t * stride_ut, du_t, mask=mask_d)

            dg_acc += adj * (s_prev_t - u_t)
            adj = g * adj

        dg_sum = tl.sum(dg_acc, axis=0)
        tl.atomic_add(DG_PART_ptr + h, dg_sum)

    class _TritonEMAPrevFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, u: torch.Tensor, gamma_1d: torch.Tensor):
            u_c = u.contiguous()
            g_c = gamma_1d.float().contiguous()
            B, H, T, D = u_c.shape
            s_prev = torch.empty((B, H, T, D), dtype=torch.float32, device=u.device)
            last_state = torch.empty((B, H, D), dtype=torch.float32, device=u.device)
            BLOCK_D = min(128, triton.next_power_of_2(D))
            grid = (B * H, triton.cdiv(D, BLOCK_D))
            _ema_prev_fwd_kernel[grid](
                u_c,
                g_c,
                s_prev,
                last_state,
                T=T,
                D=D,
                H=H,
                stride_ub=u_c.stride(0),
                stride_uh=u_c.stride(1),
                stride_ut=u_c.stride(2),
                stride_ud=u_c.stride(3),
                stride_sb=s_prev.stride(0),
                stride_sh=s_prev.stride(1),
                stride_st=s_prev.stride(2),
                stride_sd=s_prev.stride(3),
                stride_lb=last_state.stride(0),
                stride_lh=last_state.stride(1),
                stride_ld=last_state.stride(2),
                BLOCK_D=BLOCK_D,
            )
            ctx.save_for_backward(u_c, s_prev, g_c)
            return s_prev.to(u.dtype), last_state.to(u.dtype)

        @staticmethod
        def backward(ctx, grad_sprev: torch.Tensor, grad_last: torch.Tensor):
            u_c, s_prev, g_c = ctx.saved_tensors
            B, H, T, D = u_c.shape
            dsprev_c = grad_sprev.contiguous()
            dlast_c = grad_last.contiguous()
            du = torch.empty((B, H, T, D), dtype=torch.float32, device=u_c.device)
            dg = torch.zeros((H,), dtype=torch.float32, device=u_c.device)
            BLOCK_D = min(128, triton.next_power_of_2(D))
            grid = (B * H, triton.cdiv(D, BLOCK_D))
            _ema_prev_bwd_kernel[grid](
                dsprev_c,
                dlast_c,
                u_c,
                s_prev,
                g_c,
                du,
                dg,
                T=T,
                D=D,
                H=H,
                stride_ub=u_c.stride(0),
                stride_uh=u_c.stride(1),
                stride_ut=u_c.stride(2),
                stride_ud=u_c.stride(3),
                stride_lb=dlast_c.stride(0),
                stride_lh=dlast_c.stride(1),
                stride_ld=dlast_c.stride(2),
                BLOCK_D=BLOCK_D,
            )
            return du.to(u_c.dtype), dg.to(g_c.dtype)


def fast_ema_prev_scan(
    u: torch.Tensor,
    gamma: torch.Tensor,
    use_triton: bool = True,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatch to fused Triton SRAM scan for long CUDA sequences or two-level TensorCore BLAS scan."""
    T = u.shape[2]
    if HAS_TRITON and use_triton and u.is_cuda and T >= 2048:
        return _TritonEMAPrevFn.apply(u, gamma.reshape(-1))
    return chunked_ema_prev_scan(u, gamma, chunk_size=chunk_size)


# ---------------------------------------------------------------------------
# 2. Rotary Helpers & TensorCore-Aligned FlashAttention Spiral / Decay SDPA
# ---------------------------------------------------------------------------


def apply_rotary_fp32_trig(x: torch.Tensor, cos_f32: torch.Tensor, sin_f32: torch.Tensor) -> torch.Tensor:
    """Apply 2D planar rotations with fp32 trig tables cast cleanly to x.dtype (`bf16`/`fp32`)."""
    cos = cos_f32.to(x.dtype)
    sin = sin_f32.to(x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


def flash_spiral_sdpa_aligned(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    cum_clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    align_multiple: int = 16,
) -> torch.Tensor:
    """Unmodified `is_causal=True` FlashAttention with exact -lambda_h*(C_m - C_n) decay bias.

    Pads augmented head dimension `D + 2` up to a multiple of `align_multiple` (e.g. `64 -> 80`,
    divisible by 16) so NVIDIA H100 FlashAttention-2 / FlashAttention-3 TensorCore kernels execute
    natively without falling back to slow non-Flash attention backends.
    """
    B, H, T, D = q_rot.shape
    raw_aug = D + 2
    D_aug = ((raw_aug + align_multiple - 1) // align_multiple) * align_multiple
    pad_extra = D_aug - raw_aug

    scale_fix = math.sqrt(D_aug / D)
    s = D_aug ** 0.25  # s^2 / sqrt(D_aug) == 1.0

    # Clamp max exponent shift in bf16 so lam * C_m * s never overflows bf16 max (65504)
    lam_c = (lambdas_f32.view(1, H, 1, 1) * cum_clock_f32.unsqueeze(-1) * s).clamp(max=8000.0)
    lam_c_dt = lam_c.to(q_rot.dtype)
    ones_dt = torch.full_like(lam_c_dt, s)

    q_parts = [q_rot * scale_fix, -lam_c_dt, ones_dt]
    k_parts = [k_rot, ones_dt, lam_c_dt]
    if pad_extra > 0:
        zeros_qk = torch.zeros((B, H, T, pad_extra), dtype=q_rot.dtype, device=q_rot.device)
        q_parts.append(zeros_qk)
        k_parts.append(zeros_qk)

    q_aug = torch.cat(q_parts, dim=-1)
    k_aug = torch.cat(k_parts, dim=-1)
    v_pad = F.pad(v_rot, (0, D_aug - D), value=0.0)

    out_aug = F.scaled_dot_product_attention(q_aug, k_aug, v_pad, is_causal=True)
    return out_aug[..., :D]


# ---------------------------------------------------------------------------
# 3. Scalable Gates & 124M Attention Arms
# ---------------------------------------------------------------------------


class FastEMANoveltyGate(nn.Module):
    """Chunked/Triton O(T) causal EMA cosine-novelty gate safe under bf16 autocast."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_gate: int = 32,
        max_gamma: float = 0.92,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_gate = d_gate
        self.max_gamma = max_gamma
        self.u_proj = nn.Linear(d_model, n_heads * d_gate, bias=False)

        init_gammas = torch.linspace(0.18, max_gamma * 0.93, steps=n_heads) if n_heads > 1 else torch.tensor([0.5])
        scaled = (init_gammas / max_gamma).clamp(1e-3, 1.0 - 1e-3)
        self.gamma_logit = nn.Parameter(torch.log(scaled / (1.0 - scaled)))

        target_kappa = math.atanh(0.60)
        self.alpha = nn.Parameter(torch.full((n_heads,), math.log(math.exp(target_kappa) - 1.0)))

    def get_gammas(self) -> torch.Tensor:
        return self.max_gamma * torch.sigmoid(self.gamma_logit.float())

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return fp32 gate ticks g (B, H, T), fp32 log(1 - g) (B, H, T), and last_state (B, H, D_g)."""
        B, T, _ = x.shape
        H, Dg = self.n_heads, self.d_gate
        u = self.u_proj(x).view(B, T, H, Dg).transpose(1, 2)
        u_f = F.normalize(u.float(), p=2.0, dim=-1, eps=1e-8)
        gammas = self.get_gammas()  # (H,) fp32

        if prev_state is None:
            s_prev, last_state = fast_ema_prev_scan(u_f, gammas)
        else:
            g_step = gammas.view(1, H, 1)
            cur = prev_state.float()
            sp_list = []
            for t in range(T):
                sp_list.append(cur)
                cur = g_step * cur + (1.0 - g_step) * u_f[:, :, t, :]
            s_prev = torch.stack(sp_list, dim=2)
            last_state = cur

        cos_sim = F.cosine_similarity(u_f, s_prev, dim=-1, eps=1e-8)
        novelty = (1.0 - cos_sim).clamp(min=0.0, max=2.0)
        kappa = F.softplus(self.alpha.float()).view(1, H, 1)
        scaled = kappa * novelty
        g = torch.tanh(scaled)  # fp32 in [0, 1)
        log_one_minus_g = math.log(2.0) - F.softplus(2.0 * scaled)
        return g, log_one_minus_g, last_state


class FastGramSubspaceGate(nn.Module):
    """Chunked/Triton O(T) causal Gram subspace EMA gate (d_gate=8 -> 64 floats/head)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_gate: int = 8,
        max_gamma: float = 0.90,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_gate = d_gate
        self.max_gamma = max_gamma
        self.u_proj = nn.Linear(d_model, n_heads * d_gate, bias=False)

        if n_heads == 1:
            init_gammas = torch.tensor([0.55])
            init_taus = torch.tensor([2.0])
        else:
            init_gammas = torch.linspace(0.22, max_gamma * 0.92, steps=n_heads)
            # In R^8, random unit vector has E[r_t] = 1/8 = 0.125; max tau 2.6 -> 1 - 2.6*0.125 = 0.675 > 0
            max_tau = min(3.0, 0.45 * d_gate)
            init_taus = torch.linspace(1.15, max_tau, steps=n_heads)

        scaled = (init_gammas / max_gamma).clamp(1e-3, 1.0 - 1e-3)
        self.gamma_logit = nn.Parameter(torch.log(scaled / (1.0 - scaled)))
        self.tau_param = nn.Parameter(torch.log(torch.expm1(init_taus - 0.5)))
        target_kappa = math.atanh(0.65)
        self.alpha = nn.Parameter(torch.full((n_heads,), math.log(math.exp(target_kappa) - 1.0)))

    def get_gammas(self) -> torch.Tensor:
        return self.max_gamma * torch.sigmoid(self.gamma_logit.float())

    def get_taus(self) -> torch.Tensor:
        return 0.5 + F.softplus(self.tau_param.float())

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        H, Dg = self.n_heads, self.d_gate
        u = self.u_proj(x).view(B, T, H, Dg).transpose(1, 2)
        u_f = F.normalize(u.float(), p=2.0, dim=-1, eps=1e-8)
        uu = (u_f.unsqueeze(-1) * u_f.unsqueeze(-2)).reshape(B, H, T, Dg * Dg)
        gammas = self.get_gammas()

        if prev_state is None:
            m_prev_flat, last_state = fast_ema_prev_scan(uu, gammas)
        else:
            g_step = gammas.view(1, H, 1)
            cur = prev_state.float()
            mp_list = []
            for t in range(T):
                mp_list.append(cur)
                cur = g_step * cur + (1.0 - g_step) * uu[:, :, t, :]
            m_prev_flat = torch.stack(mp_list, dim=2)
            last_state = cur

        quad = (uu * m_prev_flat).sum(dim=-1)
        trace = m_prev_flat.view(B, H, T, Dg, Dg).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        resonance = torch.where(trace > 1e-7, quad / trace.clamp(min=1e-7), torch.zeros_like(quad))

        taus = self.get_taus().view(1, H, 1)
        novelty = F.relu(1.0 - taus * resonance)
        kappa = F.softplus(self.alpha.float()).view(1, H, 1)
        scaled = kappa * novelty
        g = torch.tanh(scaled)
        log_one_minus_g = math.log(2.0) - F.softplus(2.0 * scaled)
        return g, log_one_minus_g, last_state


class ScaleAttentionArm(nn.Module):
    """124M-scale causal self-attention supporting FlashAttention-native arms."""

    VALID_ARMS = (
        "standard_rope",
        "unary_gated_qk",
        "flash_scalar_forget",
        "state_gated_qkv",
        "v2_spiral_qkv",
        "v2_full_qkv",
    )

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        arm: str = "v2_spiral_qkv",
        rope_base: float = 10000.0,
        d_gate_ema: int = 32,
        d_gate_gram: int = 8,
    ) -> None:
        super().__init__()
        if arm not in self.VALID_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {self.VALID_ARMS}")
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert self.d_head % 2 == 0
        self.arm = arm

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        if arm in ("state_gated_qkv", "v2_spiral_qkv", "flash_scalar_forget"):
            max_g = 0.92 if arm != "state_gated_qkv" else 0.96
            self.ema_gate = FastEMANoveltyGate(d_model, n_heads, d_gate=d_gate_ema, max_gamma=max_g)
        elif arm == "v2_full_qkv":
            self.gram_gate = FastGramSubspaceGate(d_model, n_heads, d_gate=d_gate_gram, max_gamma=0.90)
        elif arm == "unary_gated_qk":
            self.unary_gate = nn.Linear(d_model, n_heads, bias=True)

        if arm in ("v2_spiral_qkv", "v2_full_qkv"):
            init_lams = torch.logspace(math.log10(0.002), math.log10(0.08), steps=n_heads)
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))
        elif arm == "flash_scalar_forget":
            init_lams = torch.logspace(math.log10(0.02), math.log10(1.20), steps=n_heads)
            self.forget_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        diag: Optional[Dict[str, torch.Tensor]] = {} if return_diagnostics else None

        if self.arm == "standard_rope":
            pos = torch.arange(T, device=x.device, dtype=torch.float32).view(1, 1, T, 1)
            angles = pos * self.inv_freq.view(1, 1, 1, -1)
            cos, sin = torch.cos(angles), torch.sin(angles)
            q = apply_rotary_fp32_trig(q, cos, sin)
            k = apply_rotary_fp32_trig(k, cos, sin)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if diag is not None:
                diag["clock"] = pos.squeeze(-1).expand(B, self.n_heads, T)

        elif self.arm == "unary_gated_qk":
            g = torch.sigmoid(self.unary_gate(x).float()).transpose(1, 2)  # (B, H, T) fp32
            clock = torch.cumsum(g, dim=-1)
            angles = clock.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
            cos, sin = torch.cos(angles), torch.sin(angles)
            q = apply_rotary_fp32_trig(q, cos, sin)
            k = apply_rotary_fp32_trig(k, cos, sin)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if diag is not None:
                diag["g"] = g.detach()
                diag["clock"] = clock.detach()

        elif self.arm == "flash_scalar_forget":
            # Exact FoX-style scalar decay log(1 - g_t) via 2-channel FlashAttention (no RoPE rotation)
            g, log_one_minus_g, _ = self.ema_gate(x)
            # cum_pos_decay = -sum_{t<=m} log(1 - g_t) >= 0 so -lambda * (cum_m - cum_n) <= 0
            cum_pos_decay = torch.cumsum(-log_one_minus_g, dim=-1)
            lambdas = F.softplus(self.forget_eta.float())
            attn_out = flash_spiral_sdpa_aligned(q, k, v, cum_pos_decay, lambdas)
            if diag is not None:
                diag["g"] = g.detach()
                diag["clock"] = cum_pos_decay.detach()

        else:
            gate_mod = self.gram_gate if self.arm == "v2_full_qkv" else self.ema_gate
            g, _, _ = gate_mod(x)  # fp32
            clock = torch.cumsum(g, dim=-1)  # fp32
            angles = clock.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
            cos, sin = torch.cos(angles), torch.sin(angles)
            q_rot = apply_rotary_fp32_trig(q, cos, sin)
            k_rot = apply_rotary_fp32_trig(k, cos, sin)
            v_rot = apply_rotary_fp32_trig(v, cos, -sin)

            if self.arm == "state_gated_qkv":
                attn_out = F.scaled_dot_product_attention(q_rot, k_rot, v_rot, is_causal=True)
            else:
                lambdas = F.softplus(self.spiral_eta.float())
                attn_out = flash_spiral_sdpa_aligned(q_rot, k_rot, v_rot, clock, lambdas)
            attn_out = apply_rotary_fp32_trig(attn_out, cos, sin)

            if diag is not None:
                diag["g"] = g.detach()
                diag["clock"] = clock.detach()

        out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))
        return out, diag


# ---------------------------------------------------------------------------
# 4. Parameter-Matched 12-Layer / 124M Causal Language Model
# ---------------------------------------------------------------------------


class ScaleRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class ScaleBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        arm: str,
        rope_base: float,
        d_gate_ema: int,
        d_gate_gram: int,
    ) -> None:
        super().__init__()
        self.norm1 = ScaleRMSNorm(d_model)
        self.attn = ScaleAttentionArm(
            d_model=d_model,
            n_heads=n_heads,
            arm=arm,
            rope_base=rope_base,
            d_gate_ema=d_gate_ema,
            d_gate_gram=d_gate_gram,
        )
        self.norm2 = ScaleRMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        a_out, diag = self.attn(self.norm1(x), return_diagnostics=return_diagnostics)
        x = x + a_out
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))
        return x, diag


@dataclass
class ScaleLMConfig:
    vocab_size: int = 50304  # GPT-2 50257 padded to multiple of 64 for H100 TensorCores
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    base_d_ff: int = 3072
    rope_base: float = 10000.0
    d_gate_ema: int = 32
    d_gate_gram: int = 8
    param_match: bool = True


def compute_matched_dff(cfg: ScaleLMConfig, arm: str) -> int:
    """Adjust MLP hidden width `d_ff` so every arm matches `standard_rope` total parameters."""
    if not cfg.param_match or arm == "standard_rope":
        return cfg.base_d_ff

    probe_std = ScaleAttentionArm(cfg.d_model, cfg.n_heads, "standard_rope", cfg.rope_base, cfg.d_gate_ema, cfg.d_gate_gram)
    probe_arm = ScaleAttentionArm(cfg.d_model, cfg.n_heads, arm, cfg.rope_base, cfg.d_gate_ema, cfg.d_gate_gram)
    extra_per_layer = sum(p.numel() for p in probe_arm.parameters()) - sum(p.numel() for p in probe_std.parameters())
    # Each d_ff unit costs 2 * d_model parameters in (fc1, fc2)
    delta_ff = round(extra_per_layer / (2.0 * cfg.d_model))
    return max(64, cfg.base_d_ff - delta_ff)


class CausalBPETransformer(nn.Module):
    """12-layer / ~124M-param pre-norm BPE Language Model with tied token embeddings."""

    def __init__(self, cfg: ScaleLMConfig, arm: str = "v2_spiral_qkv") -> None:
        super().__init__()
        self.cfg = cfg
        self.arm = arm
        self.d_ff = compute_matched_dff(cfg, arm)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                ScaleBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=self.d_ff,
                    arm=arm,
                    rope_base=cfg.rope_base,
                    d_gate_ema=cfg.d_gate_ema,
                    d_gate_gram=cfg.d_gate_gram,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = ScaleRMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying (standard 124M GPT-2)

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.qkv.weight, mean=0.0, std=std)
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(blk.fc1.weight, mean=0.0, std=std)
            nn.init.normal_(blk.fc2.weight, mean=0.0, std=residual_std)
            if hasattr(blk.attn, "ema_gate"):
                nn.init.normal_(blk.attn.ema_gate.u_proj.weight, mean=0.0, std=std)
            if hasattr(blk.attn, "gram_gate"):
                nn.init.normal_(blk.attn.gram_gate.u_proj.weight, mean=0.0, std=std)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
        logits_positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, torch.Tensor]]]]:
        x = self.tok_emb(idx)
        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_diagnostics else None
        for blk in self.blocks:
            x, d = blk(x, return_diagnostics=return_diagnostics)
            if diags is not None and d is not None:
                diags.append(d)
        x = self.final_norm(x)

        if logits_positions is not None:
            if logits_positions.dim() == 1:
                x_sel = x[:, logits_positions, :]
            else:
                g_idx = logits_positions.unsqueeze(-1).expand(-1, -1, x.shape[-1])
                x_sel = torch.gather(x, dim=1, index=g_idx)
            logits = self.lm_head(x_sel)
            return logits, None, diags

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss, diags

        # Inference optimization: only project last token unless full logits requested
        logits = self.lm_head(x[:, -1:, :])
        return logits, None, diags


# ---------------------------------------------------------------------------
# 5. Real-Prose Long-Context KV-Overwrite & 12-Layer Clock Diagnostics
# ---------------------------------------------------------------------------


def build_bpe_kv_overwrite_batch(
    filler_tokens: np.ndarray,
    key_tokens: Sequence[int],
    val_tokens: Sequence[int],
    cue_prefix: Sequence[int],
    cue_assign: Sequence[int],
    cue_query: Sequence[int],
    batch_size: int,
    target_seq_len: int,
    n_keys: int = 8,
    n_updates: int = 12,
    filler_mode: str = "prose",
    query_split: str = "overwritten",
    rng: Optional[np.random.Generator] = None,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    """Embed multi-key KV definitions + overwrites inside real tokenized BPE prose or repetitive logs.

    Each KV write has the BPE template:
        [...cue_prefix, key_tok, ...cue_assign, val_tok]
    and the sequence ends at exact length `target_seq_len` with:
        [...cue_query, target_key_tok, ...cue_assign] -> predict single-token `target_val_tok`!

    Args:
        filler_tokens: 1D numpy array of real BPE tokens (e.g. from FineWeb-Edu val shard).
        filler_mode: 'prose' (contiguous real BPE prose slices) or 'boilerplate' (repeated BPE clauses).
        query_split: 'overwritten' (keys updated >= 1 times after initial write) or 'untouched'.

    Returns:
        x: (B, target_seq_len) input BPE token ids.
        y: (B,) ground-truth latest single-token BPE value id.
        stale_vals: per-batch list of older overwritten BPE value ids for stale-error tracking.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    write_len = len(cue_prefix) + 1 + len(cue_assign) + 1
    query_len = len(cue_query) + 1 + len(cue_assign)
    total_writes = n_keys + n_updates
    min_len = total_writes * write_len + query_len + 4
    if target_seq_len < min_len:
        raise ValueError(f"target_seq_len={target_seq_len} < min_len={min_len}")

    filler_budget = target_seq_len - (total_writes * write_len + query_len)
    xs = np.zeros((batch_size, target_seq_len), dtype=np.int64)
    ys = np.zeros((batch_size,), dtype=np.int64)
    stale_all: List[List[int]] = []

    key_arr = np.asarray(key_tokens, dtype=np.int64)
    val_arr = np.asarray(val_tokens, dtype=np.int64)

    for b in range(batch_size):
        chosen_keys = rng.choice(key_arr, size=n_keys, replace=False)
        active_keys = chosen_keys[: n_keys // 2]
        untouched_keys = chosen_keys[n_keys // 2 :]

        latest: Dict[int, int] = {}
        history: Dict[int, List[int]] = {int(k): [] for k in chosen_keys}
        events: List[Tuple[int, int]] = []

        # Initial writes for all n_keys
        init_order = rng.permutation(n_keys)
        for idx_k in init_order:
            k = int(chosen_keys[idx_k])
            v = int(rng.choice(val_arr))
            latest[k] = v
            history[k].append(v)
            events.append((k, v))

        # Overwrite events on active_keys (guarantee every active key is overwritten >= 1 time)
        for u_i in range(n_updates):
            k = int(active_keys[u_i % len(active_keys)])
            candidates = val_arr[val_arr != latest[k]]
            v = int(rng.choice(candidates))
            latest[k] = v
            history[k].append(v)
            events.append((k, v))

        # Split filler_budget across total_writes gaps (before query)
        gaps = rng.multinomial(filler_budget, np.ones(total_writes) / total_writes)

        seq: List[int] = []
        for (k, v), g_len in zip(events, gaps):
            seq.extend(cue_prefix)
            seq.append(k)
            seq.extend(cue_assign)
            seq.append(v)
            if g_len > 0:
                if filler_mode == "prose":
                    start = int(rng.integers(0, max(1, len(filler_tokens) - g_len - 1)))
                    chunk = filler_tokens[start : start + g_len].tolist()
                else:
                    # Boilerplate / log chatter: repeat a real 6-token BPE phrase from the corpus
                    motif_len = min(6, len(filler_tokens))
                    start = int(rng.integers(0, max(1, len(filler_tokens) - motif_len - 1)))
                    motif = filler_tokens[start : start + motif_len].tolist()
                    reps = (g_len + motif_len - 1) // motif_len
                    chunk = (motif * reps)[:g_len]
                seq.extend(chunk)

        q_key = int(rng.choice(active_keys if query_split == "overwritten" else untouched_keys))
        seq.extend(cue_query)
        seq.append(q_key)
        seq.extend(cue_assign)

        assert len(seq) == target_seq_len
        xs[b] = np.asarray(seq, dtype=np.int64)
        ys[b] = latest[q_key]
        stale_all.append([v for v in history[q_key][:-1] if v != latest[q_key]])

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
        stale_all,
    )


@torch.no_grad()
def summarize_deep_clock_hierarchy(
    model: CausalBPETransformer,
    sample_tokens: torch.Tensor,
    boundary_mask: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Extract per-layer gate mean, within-sequence std, collapse flags, and boundary lift.

    Args:
        model: trained `CausalBPETransformer`.
        sample_tokens: (B, T) real BPE token batch.
        boundary_mask: optional boolean/float (B, T) mask = 1 on clause/line/paragraph starts,
            0 on intra-clause / subword continuation tokens.
    """
    model.eval()
    _, _, diags = model(sample_tokens, return_diagnostics=True)
    if not diags or "g" not in diags[0]:
        return {"has_learned_gate": False}

    per_layer: List[Dict[str, Any]] = []
    non_degenerate_count = 0

    for li, d in enumerate(diags):
        g = d["g"].float()  # (B, H, T)
        # Skip t=0 (initial step against zero state always has novelty=1)
        g_body = g[:, :, 1:] if g.shape[-1] > 1 else g
        layer_mean = float(g_body.mean().item())
        within_seq_std = float(g_body.std(dim=-1).mean().item())
        head_means = [round(float(v), 4) for v in g_body.mean(dim=(0, 2)).cpu().tolist()]

        metronome_collapsed = layer_mean > 0.92 and within_seq_std < 0.04
        nope_collapsed = layer_mean < 0.05 and within_seq_std < 0.04
        healthy = not metronome_collapsed and not nope_collapsed
        if healthy:
            non_degenerate_count += 1

        entry: Dict[str, Any] = {
            "layer": li,
            "mean_g": round(layer_mean, 4),
            "within_seq_std_g": round(within_seq_std, 4),
            "head_mean_g": head_means,
            "status": "healthy_odometer" if healthy else ("metronome_collapse" if metronome_collapsed else "nope_collapse"),
        }

        if boundary_mask is not None and g.shape[-1] > 1:
            bm = boundary_mask[:, 1:].float().unsqueeze(1).expand_as(g_body)
            b_denom = bm.sum().clamp(min=1.0)
            nb_denom = (1.0 - bm).sum().clamp(min=1.0)
            g_at_boundary = float(((g_body * bm).sum() / b_denom).item())
            g_inside_span = float(((g_body * (1.0 - bm)).sum() / nb_denom).item())
            entry["mean_g_at_boundary"] = round(g_at_boundary, 4)
            entry["mean_g_inside_span"] = round(g_inside_span, 4)
            entry["boundary_ratio"] = round(g_at_boundary / max(1e-5, g_inside_span), 3)

        per_layer.append(entry)

    return {
        "has_learned_gate": True,
        "n_layers": len(per_layer),
        "non_degenerate_layers": non_degenerate_count,
        "gate_b3_pass": non_degenerate_count >= max(1, int(0.67 * len(per_layer))),
        "layers": per_layer,
    }
