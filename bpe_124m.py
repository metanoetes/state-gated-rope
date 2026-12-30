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
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    HAS_FLEX_ATTN = True
except Exception:
    HAS_FLEX_ATTN = False

_FLEX_MASK_CACHE: Dict[Tuple[int, str], Any] = {}
_COMPILED_FLEX_FN: Any = None


def _get_flex_causal_mask_and_fn(T: int, device: torch.device) -> Tuple[Any, Any]:
    global _COMPILED_FLEX_FN
    key = (T, str(device))
    if key not in _FLEX_MASK_CACHE:
        def _causal_mask(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx

        _FLEX_MASK_CACHE[key] = create_block_mask(_causal_mask, B=None, H=None, Q_LEN=T, KV_LEN=T, device=device)
    if _COMPILED_FLEX_FN is None:
        _COMPILED_FLEX_FN = torch.compile(flex_attention) if (device.type == "cuda" and hasattr(torch, "compile")) else flex_attention
    return _FLEX_MASK_CACHE[key], _COMPILED_FLEX_FN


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
    use_triton: bool = False,
    chunk_size: int = 128,
    fast_bf16_intra: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatch two-level parallel TensorCore/BLAS chunked scan (O(T) memory, O(1) chunk depth)."""
    T = u.shape[2]
    if HAS_TRITON and use_triton and u.is_cuda and T >= 2048:
        return _TritonEMAPrevFn.apply(u, gamma.reshape(-1))
    if fast_bf16_intra and u.is_cuda and T > chunk_size:
        return _chunked_ema_prev_scan_bf16_tc(u, gamma, chunk_size=chunk_size)
    return chunked_ema_prev_scan(u, gamma, chunk_size=chunk_size)


def _chunked_ema_prev_scan_bf16_tc(
    u: torch.Tensor,
    gamma: torch.Tensor,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """H100 TensorCore-accelerated two-level chunked EMA scan (`bf16` intra-chunk GEMM + `fp32` inter-chunk)."""
    orig_dtype = u.dtype
    B, H, T, D = u.shape
    g = gamma.float().reshape(1, H, 1, 1).clamp(1e-7, 1.0 - 1e-7)
    log_g = torch.log(g)

    C = chunk_size
    n_chunks = (T + C - 1) // C
    T_pad = n_chunks * C
    u_bf16 = u.to(torch.bfloat16)
    if T_pad > T:
        u_bf16 = F.pad(u_bf16, (0, 0, 0, T_pad - T), value=0.0)
    u_chunks = u_bf16.view(B, H, n_chunks, C, D)

    j_idx = torch.arange(C, device=u.device, dtype=torch.float32)
    g_5d = g.view(1, H, 1, 1, 1)
    log_g_5d = log_g.view(1, H, 1, 1, 1)

    # 1. Intra-chunk end state via 1xC bf16 TensorCore GEMM (avoids 48MB 5D fp32 broadcast)
    w_end_row = ((1.0 - g_5d) * torch.exp(log_g_5d * (C - 1.0 - j_idx).view(1, 1, 1, 1, C))).to(torch.bfloat16)
    local_end = torch.matmul(w_end_row, u_chunks).squeeze(3).float()  # (B, H, Nc, D) fp32

    # 2. Exact fp32 inter-chunk scan across Nc chunks
    c_idx = torch.arange(n_chunks, device=u.device, dtype=torch.float32)
    c_dt = (c_idx.view(n_chunks, 1) - 1.0 - c_idx.view(1, n_chunks)).view(1, 1, n_chunks, n_chunks)
    c_lower = (c_idx.view(n_chunks, 1) > c_idx.view(1, n_chunks)).view(1, 1, n_chunks, n_chunks)
    w_inter = torch.where(
        c_lower,
        torch.exp((log_g * float(C)) * c_dt.clamp(min=0.0)),
        torch.zeros(1, H, n_chunks, n_chunks, dtype=torch.float32, device=u.device),
    )
    h_enter = torch.matmul(w_inter, local_end)  # (B, H, Nc, D) fp32

    # 3. Intra-chunk strict-lower bf16 TensorCore GEMM + decayed chunk-entry state
    dt_intra = (j_idx.view(C, 1) - 1.0 - j_idx.view(1, C)).view(1, 1, 1, C, C)
    lower_intra = (j_idx.view(C, 1) > j_idx.view(1, C)).view(1, 1, 1, C, C)
    w_strict_bf16 = torch.where(
        lower_intra,
        (1.0 - g_5d) * torch.exp(log_g_5d * dt_intra.clamp(min=0.0)),
        torch.zeros(1, H, 1, C, C, dtype=torch.float32, device=u.device),
    ).to(torch.bfloat16)
    decay_bf16 = torch.exp(log_g_5d * j_idx.view(1, 1, 1, C, 1)).to(torch.bfloat16)
    s_prev_chunks = torch.matmul(w_strict_bf16, u_chunks) + decay_bf16 * h_enter.to(torch.bfloat16).unsqueeze(3)
    s_prev_full = s_prev_chunks.reshape(B, H, T_pad, D)[:, :, :T, :]

    g_last = g.view(1, H, 1)
    last_state = g_last * s_prev_full[:, :, T - 1, :].float() + (1.0 - g_last) * u[:, :, T - 1, :].float()
    return s_prev_full.to(orig_dtype), last_state.to(orig_dtype)


# ---------------------------------------------------------------------------
# 2. Rotary Helpers & TensorCore-Aligned FlashAttention Spiral / Decay SDPA
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit
    def _clock_rotary_fwd_kernel(
        X_ptr,
        C_ptr,
        F_ptr,
        Y_ptr,
        N_ROWS,
        sign,
        scale,
        P: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_p = tl.arange(0, BLOCK_P)
        mask_r = offs_r < N_ROWS
        mask_p = offs_p < P
        mask = mask_r[:, None] & mask_p[None, :]

        c = tl.load(C_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        freq = tl.load(F_ptr + offs_p, mask=mask_p, other=0.0).to(tl.float32)
        phi = (sign * c[:, None]) * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        base_even = offs_r[:, None] * (2 * P) + 2 * offs_p[None, :]
        x0 = tl.load(X_ptr + base_even, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + base_even + 1, mask=mask, other=0.0).to(tl.float32)

        y0 = (x0 * cos_p - x1 * sin_p) * scale
        y1 = (x0 * sin_p + x1 * cos_p) * scale
        tl.store(Y_ptr + base_even, y0, mask=mask)
        tl.store(Y_ptr + base_even + 1, y1, mask=mask)

    @triton.jit
    def _clock_rotary_bwd_kernel(
        DY_ptr,
        X_ptr,
        C_ptr,
        F_ptr,
        DX_ptr,
        DC_ptr,
        N_ROWS,
        sign,
        scale,
        P: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_p = tl.arange(0, BLOCK_P)
        mask_r = offs_r < N_ROWS
        mask_p = offs_p < P
        mask = mask_r[:, None] & mask_p[None, :]

        c = tl.load(C_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        freq = tl.load(F_ptr + offs_p, mask=mask_p, other=0.0).to(tl.float32)
        phi = (sign * c[:, None]) * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        base_even = offs_r[:, None] * (2 * P) + 2 * offs_p[None, :]
        x0 = tl.load(X_ptr + base_even, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + base_even + 1, mask=mask, other=0.0).to(tl.float32)
        dy0 = tl.load(DY_ptr + base_even, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(DY_ptr + base_even + 1, mask=mask, other=0.0).to(tl.float32)

        y0 = (x0 * cos_p - x1 * sin_p) * scale
        y1 = (x0 * sin_p + x1 * cos_p) * scale
        dx0 = (dy0 * cos_p + dy1 * sin_p) * scale
        dx1 = (-dy0 * sin_p + dy1 * cos_p) * scale

        tl.store(DX_ptr + base_even, dx0, mask=mask)
        tl.store(DX_ptr + base_even + 1, dx1, mask=mask)

        dphi = tl.where(mask, (dy1 * y0 - dy0 * y1) * (sign * freq[None, :]), 0.0)
        dc_row = tl.sum(dphi, axis=1)
        tl.store(DC_ptr + offs_r, dc_row, mask=mask_r)

    @triton.jit
    def _fused_qkv_62_2_fwd_kernel(
        QKV_ptr,
        C_ptr,
        LAM_ptr,
        F_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        T,
        H: tl.constexpr,
        scale_q,
        s_val,
        BLOCK_T: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_p = tl.arange(0, 32)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        is_rot_qk = offs_p[None, :] < 31

        c_off = (b * H + h) * T + offs_t
        c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        lam = tl.load(LAM_ptr + h).to(tl.float32)
        freq = tl.load(F_ptr + offs_p).to(tl.float32)

        phi = c[:, None] * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        # QKV layout: (B, T, 3, H, 64)
        bt_base = (b * T + offs_t[:, None]) * (3 * H * 64) + h * 64 + 2 * offs_p[None, :]
        out_base = ((b * H + h) * T + offs_t[:, None]) * 64 + 2 * offs_p[None, :]

        # Q (item = 0)
        q0 = tl.load(QKV_ptr + bt_base, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.load(QKV_ptr + bt_base + 1, mask=mask, other=0.0).to(tl.float32)
        lam_c = tl.minimum(lam * c * s_val, 8000.0)[:, None]
        qy0 = tl.where(is_rot_qk, (q0 * cos_p - q1 * sin_p) * scale_q, -lam_c)
        qy1 = tl.where(is_rot_qk, (q0 * sin_p + q1 * cos_p) * scale_q, s_val)
        tl.store(Q_ptr + out_base, qy0, mask=mask)
        tl.store(Q_ptr + out_base + 1, qy1, mask=mask)

        # K (item = 1)
        k_in = bt_base + H * 64
        k0 = tl.load(QKV_ptr + k_in, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + k_in + 1, mask=mask, other=0.0).to(tl.float32)
        ky0 = tl.where(is_rot_qk, k0 * cos_p - k1 * sin_p, s_val)
        ky1 = tl.where(is_rot_qk, k0 * sin_p + k1 * cos_p, lam_c)
        tl.store(K_ptr + out_base, ky0, mask=mask)
        tl.store(K_ptr + out_base + 1, ky1, mask=mask)

        # V (item = 2, all 32 planes rotated by -phi)
        v_in = bt_base + 2 * H * 64
        v0 = tl.load(QKV_ptr + v_in, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(QKV_ptr + v_in + 1, mask=mask, other=0.0).to(tl.float32)
        vy0 = v0 * cos_p + v1 * sin_p
        vy1 = -v0 * sin_p + v1 * cos_p
        tl.store(V_ptr + out_base, vy0, mask=mask)
        tl.store(V_ptr + out_base + 1, vy1, mask=mask)

    @triton.jit
    def _fused_qkv_62_2_bwd_kernel(
        DQ_ptr,
        DK_ptr,
        DV_ptr,
        QKV_ptr,
        C_ptr,
        LAM_ptr,
        F_ptr,
        DQKV_ptr,
        DC_ptr,
        DLAM_ptr,
        T,
        H: tl.constexpr,
        scale_q,
        s_val,
        BLOCK_T: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_p = tl.arange(0, 32)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        is_rot_qk = offs_p[None, :] < 31
        is_spiral = offs_p[None, :] == 31

        c_off = (b * H + h) * T + offs_t
        c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        lam = tl.load(LAM_ptr + h).to(tl.float32)
        freq = tl.load(F_ptr + offs_p).to(tl.float32)

        phi = c[:, None] * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        bt_base = (b * T + offs_t[:, None]) * (3 * H * 64) + h * 64 + 2 * offs_p[None, :]
        out_base = ((b * H + h) * T + offs_t[:, None]) * 64 + 2 * offs_p[None, :]

        # Q backward
        q0 = tl.load(QKV_ptr + bt_base, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.load(QKV_ptr + bt_base + 1, mask=mask, other=0.0).to(tl.float32)
        dqy0 = tl.load(DQ_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
        dqy1 = tl.load(DQ_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
        qy0 = (q0 * cos_p - q1 * sin_p) * scale_q
        qy1 = (q0 * sin_p + q1 * cos_p) * scale_q
        dq0 = tl.where(is_rot_qk, (dqy0 * cos_p + dqy1 * sin_p) * scale_q, 0.0)
        dq1 = tl.where(is_rot_qk, (-dqy0 * sin_p + dqy1 * cos_p) * scale_q, 0.0)
        tl.store(DQKV_ptr + bt_base, dq0, mask=mask)
        tl.store(DQKV_ptr + bt_base + 1, dq1, mask=mask)

        # K backward
        k_in = bt_base + H * 64
        k0 = tl.load(QKV_ptr + k_in, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + k_in + 1, mask=mask, other=0.0).to(tl.float32)
        dky0 = tl.load(DK_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
        dky1 = tl.load(DK_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
        ky0 = k0 * cos_p - k1 * sin_p
        ky1 = k0 * sin_p + k1 * cos_p
        dk0 = tl.where(is_rot_qk, dky0 * cos_p + dky1 * sin_p, 0.0)
        dk1 = tl.where(is_rot_qk, -dky0 * sin_p + dky1 * cos_p, 0.0)
        tl.store(DQKV_ptr + k_in, dk0, mask=mask)
        tl.store(DQKV_ptr + k_in + 1, dk1, mask=mask)

        # V backward (all 32 planes, forward was -phi)
        v_in = bt_base + 2 * H * 64
        v0 = tl.load(QKV_ptr + v_in, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(QKV_ptr + v_in + 1, mask=mask, other=0.0).to(tl.float32)
        dvy0 = tl.load(DV_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
        dvy1 = tl.load(DV_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
        vy0 = v0 * cos_p + v1 * sin_p
        vy1 = -v0 * sin_p + v1 * cos_p
        dv0 = dvy0 * cos_p - dvy1 * sin_p
        dv1 = dvy0 * sin_p + dvy1 * cos_p
        tl.store(DQKV_ptr + v_in, dv0, mask=mask)
        tl.store(DQKV_ptr + v_in + 1, dv1, mask=mask)

        # Clock & lambda gradients
        dphi_qk = tl.where(is_rot_qk & mask, ((dqy1 * qy0 - dqy0 * qy1) + (dky1 * ky0 - dky0 * ky1)) * freq[None, :], 0.0)
        dphi_v = tl.where(mask, -(dvy1 * vy0 - dvy0 * vy1) * freq[None, :], 0.0)

        unclamped = (lam * c * s_val) < 8000.0
        dz_mat = tl.where(is_spiral & mask & unclamped[:, None], -dqy0 + dky1, 0.0)
        dz_t = tl.sum(dz_mat, axis=1)

        dc_t = tl.sum(dphi_qk + dphi_v, axis=1) + dz_t * (lam * s_val)
        tl.store(DC_ptr + c_off, dc_t, mask=mask_t)

        dlam_block = tl.sum(dz_t * c * s_val, axis=0)
        tl.atomic_add(DLAM_ptr + h, dlam_block)

    @triton.jit
    def _fused_qkv_dekker_60_4_fwd_kernel(
        QKV_ptr,
        C_ptr,
        LAM_ptr,
        F_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        T,
        H: tl.constexpr,
        scale_q,
        s_bf16,
        z_scale,
        ROTARY: tl.constexpr,
        SPLIT_BF16: tl.constexpr,
        BLOCK_T: tl.constexpr,
        V_ROTARY: tl.constexpr = True,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_p = tl.arange(0, 32)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        is_content_qk = offs_p[None, :] < 30
        is_hi_pair = offs_p[None, :] == 30

        c_off = (b * H + h) * T + offs_t
        c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        lam = tl.load(LAM_ptr + h).to(tl.float32)

        z_full = (lam * c) * z_scale
        if SPLIT_BF16:
            z_hi = z_full.to(tl.bfloat16).to(tl.float32)
            z_lo = (z_full - z_hi).to(tl.bfloat16).to(tl.float32)
        else:
            z_hi = z_full
            z_lo = tl.zeros_like(z_full)
        z_pair = tl.where(is_hi_pair, z_hi[:, None], z_lo[:, None])

        # Compact 184-channel QKV layout: (B, T, H, 184) -> Q[0:60], K[60:120], V[120:184]
        in_row = ((b * T + offs_t[:, None]) * H + h) * 184
        qk_off = 2 * offs_p[None, :]
        out_base = ((b * H + h) * T + offs_t[:, None]) * 64 + qk_off

        q0 = tl.load(QKV_ptr + in_row + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        q1 = tl.load(QKV_ptr + in_row + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k0 = tl.load(QKV_ptr + in_row + 60 + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + in_row + 60 + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        v0 = tl.load(QKV_ptr + in_row + 120 + qk_off, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(QKV_ptr + in_row + 120 + qk_off + 1, mask=mask, other=0.0).to(tl.float32)

        if ROTARY:
            freq = tl.load(F_ptr + offs_p).to(tl.float32)
            phi = c[:, None] * freq[None, :]
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)
            qc0 = (q0 * cos_p - q1 * sin_p) * scale_q
            qc1 = (q0 * sin_p + q1 * cos_p) * scale_q
            kc0 = k0 * cos_p - k1 * sin_p
            kc1 = k0 * sin_p + k1 * cos_p
            if V_ROTARY:
                vy0 = v0 * cos_p + v1 * sin_p
                vy1 = -v0 * sin_p + v1 * cos_p
            else:
                vy0 = v0
                vy1 = v1
        else:
            qc0 = q0 * scale_q
            qc1 = q1 * scale_q
            kc0 = k0
            kc1 = k1
            vy0 = v0
            vy1 = v1

        qy0 = tl.where(is_content_qk, qc0, -z_pair)
        qy1 = tl.where(is_content_qk, qc1, s_bf16)
        ky0 = tl.where(is_content_qk, kc0, s_bf16)
        ky1 = tl.where(is_content_qk, kc1, z_pair)

        tl.store(Q_ptr + out_base, qy0, mask=mask)
        tl.store(Q_ptr + out_base + 1, qy1, mask=mask)
        tl.store(K_ptr + out_base, ky0, mask=mask)
        tl.store(K_ptr + out_base + 1, ky1, mask=mask)
        tl.store(V_ptr + out_base, vy0, mask=mask)
        tl.store(V_ptr + out_base + 1, vy1, mask=mask)

    @triton.jit
    def _fused_qkv_dekker_60_4_bwd_kernel(
        DQ_ptr,
        DK_ptr,
        DV_ptr,
        QKV_ptr,
        C_ptr,
        LAM_ptr,
        F_ptr,
        DQKV_ptr,
        DC_ptr,
        DLAM_ptr,
        T,
        H: tl.constexpr,
        scale_q,
        z_scale,
        ROTARY: tl.constexpr,
        BLOCK_T: tl.constexpr,
        V_ROTARY: tl.constexpr = True,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_p = tl.arange(0, 32)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        is_content_qk = offs_p[None, :] < 30
        is_hi_pair = offs_p[None, :] == 30

        c_off = (b * H + h) * T + offs_t
        c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        lam = tl.load(LAM_ptr + h).to(tl.float32)

        in_row = ((b * T + offs_t[:, None]) * H + h) * 184
        qk_off = 2 * offs_p[None, :]
        out_base = ((b * H + h) * T + offs_t[:, None]) * 64 + qk_off

        dqy0 = tl.load(DQ_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
        dqy1 = tl.load(DQ_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
        dky0 = tl.load(DK_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
        dky1 = tl.load(DK_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
        dvy0 = tl.load(DV_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
        dvy1 = tl.load(DV_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)

        if ROTARY:
            freq = tl.load(F_ptr + offs_p).to(tl.float32)
            phi = c[:, None] * freq[None, :]
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)

            q0 = tl.load(QKV_ptr + in_row + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            q1 = tl.load(QKV_ptr + in_row + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            k0 = tl.load(QKV_ptr + in_row + 60 + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            k1 = tl.load(QKV_ptr + in_row + 60 + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            v0 = tl.load(QKV_ptr + in_row + 120 + qk_off, mask=mask, other=0.0).to(tl.float32)
            v1 = tl.load(QKV_ptr + in_row + 120 + qk_off + 1, mask=mask, other=0.0).to(tl.float32)

            qy0 = (q0 * cos_p - q1 * sin_p) * scale_q
            qy1 = (q0 * sin_p + q1 * cos_p) * scale_q
            dq0 = (dqy0 * cos_p + dqy1 * sin_p) * scale_q
            dq1 = (-dqy0 * sin_p + dqy1 * cos_p) * scale_q

            ky0 = k0 * cos_p - k1 * sin_p
            ky1 = k0 * sin_p + k1 * cos_p
            dk0 = dky0 * cos_p + dky1 * sin_p
            dk1 = -dky0 * sin_p + dky1 * cos_p

            dphi_qk = tl.where(
                is_content_qk & mask,
                ((dqy1 * qy0 - dqy0 * qy1) + (dky1 * ky0 - dky0 * ky1)) * freq[None, :],
                0.0,
            )
            if V_ROTARY:
                vy0 = v0 * cos_p + v1 * sin_p
                vy1 = -v0 * sin_p + v1 * cos_p
                dv0 = dvy0 * cos_p - dvy1 * sin_p
                dv1 = dvy0 * sin_p + dvy1 * cos_p
                dphi_v = tl.where(mask, -(dvy1 * vy0 - dvy0 * vy1) * freq[None, :], 0.0)
                dc_rot_t = tl.sum(dphi_qk + dphi_v, axis=1)
            else:
                dv0 = dvy0
                dv1 = dvy1
                dc_rot_t = tl.sum(dphi_qk, axis=1)
        else:
            dq0 = dqy0 * scale_q
            dq1 = dqy1 * scale_q
            dk0 = dky0
            dk1 = dky1
            dv0 = dvy0
            dv1 = dvy1
            dc_rot_t = tl.zeros([BLOCK_T], dtype=tl.float32)

        tl.store(DQKV_ptr + in_row + qk_off, dq0, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + in_row + qk_off + 1, dq1, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + in_row + 60 + qk_off, dk0, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + in_row + 60 + qk_off + 1, dk1, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + in_row + 120 + qk_off, dv0, mask=mask)
        tl.store(DQKV_ptr + in_row + 120 + qk_off + 1, dv1, mask=mask)

        dz_mat = tl.where(is_hi_pair & mask, -dqy0 + dky1, 0.0)
        dz_t = tl.sum(dz_mat, axis=1)

        dc_t = dc_rot_t + dz_t * (lam * z_scale)
        tl.store(DC_ptr + c_off, dc_t, mask=mask_t)

        dlam_block = tl.sum(dz_t * c * z_scale, axis=0)
        tl.atomic_add(DLAM_ptr + h, dlam_block)

    @triton.jit
    def _fused_out_rotary_bthd_fwd_kernel(
        X_ptr,
        C_ptr,
        F_ptr,
        Y_ptr,
        T,
        H: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_p = tl.arange(0, 32)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        c_off = (b * H + h) * T + offs_t
        c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        freq = tl.load(F_ptr + offs_p).to(tl.float32)
        phi = c[:, None] * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        in_base = ((b * H + h) * T + offs_t[:, None]) * 64 + 2 * offs_p[None, :]
        out_base = ((b * T + offs_t[:, None]) * H + h) * 64 + 2 * offs_p[None, :]

        x0 = tl.load(X_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + in_base + 1, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y_ptr + out_base, x0 * cos_p - x1 * sin_p, mask=mask)
        tl.store(Y_ptr + out_base + 1, x0 * sin_p + x1 * cos_p, mask=mask)

    @triton.jit
    def _fused_out_rotary_bthd_bwd_kernel(
        DY_ptr,
        X_ptr,
        C_ptr,
        F_ptr,
        DX_ptr,
        DC_ptr,
        T,
        H: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_p = tl.arange(0, 32)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        c_off = (b * H + h) * T + offs_t
        c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        freq = tl.load(F_ptr + offs_p).to(tl.float32)
        phi = c[:, None] * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        in_base = ((b * H + h) * T + offs_t[:, None]) * 64 + 2 * offs_p[None, :]
        out_base = ((b * T + offs_t[:, None]) * H + h) * 64 + 2 * offs_p[None, :]

        x0 = tl.load(X_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + in_base + 1, mask=mask, other=0.0).to(tl.float32)
        dy0 = tl.load(DY_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(DY_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)

        y0 = x0 * cos_p - x1 * sin_p
        y1 = x0 * sin_p + x1 * cos_p
        tl.store(DX_ptr + in_base, dy0 * cos_p + dy1 * sin_p, mask=mask)
        tl.store(DX_ptr + in_base + 1, -dy0 * sin_p + dy1 * cos_p, mask=mask)

        dphi = tl.where(mask, (dy1 * y0 - dy0 * y1) * freq[None, :], 0.0)
        tl.store(DC_ptr + c_off, tl.sum(dphi, axis=1), mask=mask_t)


@torch.library.custom_op("sgr::fused_qkv_62_2_fwd", mutates_args=())
def _fused_qkv_62_2_fwd_op(
    qkv: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _, H, D = qkv.shape
    scale_q = math.sqrt(D / (D - 2))
    s_val = D ** 0.25
    if HAS_TRITON and qkv.is_cuda and D == 64:
        qkv_c = qkv.contiguous()
        c_c = clock_f32.contiguous()
        l_c = lambdas_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        q_out = torch.empty((B, H, T, 64), dtype=qkv.dtype, device=qkv.device)
        k_out = torch.empty((B, H, T, 64), dtype=qkv.dtype, device=qkv.device)
        v_out = torch.empty((B, H, T, 64), dtype=qkv.dtype, device=qkv.device)
        BLOCK_T = 32
        _fused_qkv_62_2_fwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            qkv_c, c_c, l_c, f_c, q_out, k_out, v_out, T=T, H=H, scale_q=scale_q, s_val=s_val, BLOCK_T=BLOCK_T
        )
        return q_out, k_out, v_out

    q = qkv[:, :, 0].transpose(1, 2)
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)
    D_rot = D - 2
    P_all = D // 2
    angles = clock_f32.unsqueeze(-1) * inv_freq_f32[:P_all].view(1, 1, 1, P_all)
    cos_dt = torch.cos(angles).to(qkv.dtype)
    sin_dt = torch.sin(angles).to(qkv.dtype)
    q_rot = apply_rotary_pre_cast(q[..., :D_rot], cos_dt[..., :-1], sin_dt[..., :-1], scale=scale_q)
    k_rot = apply_rotary_pre_cast(k[..., :D_rot], cos_dt[..., :-1], sin_dt[..., :-1])
    v_rot = apply_rotary_pre_cast(v, cos_dt, -sin_dt).contiguous()
    lam_c = (lambdas_f32.view(1, H, 1, 1) * clock_f32.unsqueeze(-1) * s_val).clamp(max=8000.0).to(qkv.dtype)
    ones_dt = torch.full_like(lam_c, s_val)
    return (
        torch.cat([q_rot, -lam_c, ones_dt], dim=-1).contiguous(),
        torch.cat([k_rot, ones_dt, lam_c], dim=-1).contiguous(),
        v_rot,
    )


@_fused_qkv_62_2_fwd_op.register_fake
def _(
    qkv: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _, H, D = qkv.shape
    return (
        qkv.new_empty((B, H, T, D)),
        qkv.new_empty((B, H, T, D)),
        qkv.new_empty((B, H, T, D)),
    )


@torch.library.custom_op("sgr::fused_qkv_62_2_bwd", mutates_args=())
def _fused_qkv_62_2_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _, H, D = qkv.shape
    scale_q = math.sqrt(D / (D - 2))
    s_val = D ** 0.25
    if HAS_TRITON and qkv.is_cuda and D == 64:
        dq_c, dk_c, dv_c = dq.contiguous(), dk.contiguous(), dv.contiguous()
        qkv_c = qkv.contiguous()
        c_c = clock_f32.contiguous()
        l_c = lambdas_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        dqkv = torch.empty_like(qkv_c)
        dc = torch.empty_like(c_c)
        dlam = torch.zeros_like(l_c)
        BLOCK_T = 32
        _fused_qkv_62_2_bwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            dq_c, dk_c, dv_c, qkv_c, c_c, l_c, f_c, dqkv, dc, dlam, T=T, H=H, scale_q=scale_q, s_val=s_val, BLOCK_T=BLOCK_T
        )
        return dqkv, dc, dlam

    # Analytical CPU fallback matching _fused_qkv_62_2_bwd_kernel exactly
    P_all = D // 2
    P_rot = P_all - 1
    angles = clock_f32.unsqueeze(-1) * inv_freq_f32[:P_all].view(1, 1, 1, P_all)
    cos_f, sin_f = torch.cos(angles), torch.sin(angles)

    q = qkv[:, :, 0].transpose(1, 2).float()
    k = qkv[:, :, 1].transpose(1, 2).float()
    v = qkv[:, :, 2].transpose(1, 2).float()
    dq_f, dk_f, dv_f = dq.float(), dk.float(), dv.float()

    cos_qk, sin_qk = cos_f[..., :P_rot], sin_f[..., :P_rot]
    q0, q1 = q[..., : 2 * P_rot : 2], q[..., 1 : 2 * P_rot : 2]
    dqy0, dqy1 = dq_f[..., : 2 * P_rot : 2], dq_f[..., 1 : 2 * P_rot : 2]
    qy0 = (q0 * cos_qk - q1 * sin_qk) * scale_q
    qy1 = (q0 * sin_qk + q1 * cos_qk) * scale_q
    dq0 = (dqy0 * cos_qk + dqy1 * sin_qk) * scale_q
    dq1 = (-dqy0 * sin_qk + dqy1 * cos_qk) * scale_q
    dq_bhtd = F.pad(torch.stack([dq0, dq1], dim=-1).flatten(-2), (0, 2), value=0.0)

    k0, k1 = k[..., : 2 * P_rot : 2], k[..., 1 : 2 * P_rot : 2]
    dky0, dky1 = dk_f[..., : 2 * P_rot : 2], dk_f[..., 1 : 2 * P_rot : 2]
    ky0 = k0 * cos_qk - k1 * sin_qk
    ky1 = k0 * sin_qk + k1 * cos_qk
    dk0 = dky0 * cos_qk + dky1 * sin_qk
    dk1 = -dky0 * sin_qk + dky1 * cos_qk
    dk_bhtd = F.pad(torch.stack([dk0, dk1], dim=-1).flatten(-2), (0, 2), value=0.0)

    v0, v1 = v[..., 0::2], v[..., 1::2]
    dvy0, dvy1 = dv_f[..., 0::2], dv_f[..., 1::2]
    vy0 = v0 * cos_f + v1 * sin_f
    vy1 = -v0 * sin_f + v1 * cos_f
    dv0 = dvy0 * cos_f - dvy1 * sin_f
    dv1 = dvy0 * sin_f + dvy1 * cos_f
    dv_bhtd = torch.stack([dv0, dv1], dim=-1).flatten(-2)

    dqkv_out = torch.stack([dq_bhtd.transpose(1, 2), dk_bhtd.transpose(1, 2), dv_bhtd.transpose(1, 2)], dim=2).to(qkv.dtype)

    freq_qk = inv_freq_f32[:P_rot].view(1, 1, 1, P_rot)
    freq_v = inv_freq_f32[:P_all].view(1, 1, 1, P_all)
    dc_rot = (((dqy1 * qy0 - dqy0 * qy1) + (dky1 * ky0 - dky0 * ky1)) * freq_qk).sum(dim=-1) - (
        (dvy1 * vy0 - dvy0 * vy1) * freq_v
    ).sum(dim=-1)
    unclamped = ((lambdas_f32.view(1, H, 1) * clock_f32 * s_val) < 8000.0).float()
    dz = (-dq_f[..., -2] + dk_f[..., -1]) * unclamped
    dc_out = dc_rot + dz * (lambdas_f32.view(1, H, 1) * s_val)
    dlam_out = (dz * clock_f32 * s_val).sum(dim=(0, 2))
    return dqkv_out.contiguous(), dc_out.to(clock_f32.dtype).contiguous(), dlam_out.to(lambdas_f32.dtype).contiguous()


@_fused_qkv_62_2_bwd_op.register_fake
def _(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(qkv, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, memory_format=torch.contiguous_format),
        torch.empty_like(lambdas_f32, memory_format=torch.contiguous_format),
    )


def _qkv_62_2_setup(ctx, inputs, output):
    qkv, clock_f32, lambdas_f32, inv_freq_f32 = inputs
    ctx.save_for_backward(qkv, clock_f32, lambdas_f32, inv_freq_f32)


def _qkv_62_2_bwd(ctx, dq, dk, dv):
    qkv, clock_f32, lambdas_f32, inv_freq_f32 = ctx.saved_tensors
    dqkv, dc, dlam = _fused_qkv_62_2_bwd_op(dq, dk, dv, qkv, clock_f32, lambdas_f32, inv_freq_f32)
    return dqkv, dc, dlam, None


_fused_qkv_62_2_fwd_op.register_autograd(_qkv_62_2_bwd, setup_context=_qkv_62_2_setup)


@torch.library.custom_op("sgr::fused_qkv_dekker_60_4_fwd", mutates_args=())
def _fused_qkv_dekker_60_4_fwd_op(
    qkv_184: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    rotary_enabled: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, C_tot = qkv_184.shape
    D = (C_tot + 8) // 3
    D_rot = D - 4
    scale_q = math.sqrt(D / D_rot)
    s_bf16 = float(torch.tensor(D ** 0.25, dtype=torch.bfloat16).item())
    z_scale = math.sqrt(D) / s_bf16
    split_bf16 = qkv_184.dtype == torch.bfloat16

    if HAS_TRITON and qkv_184.is_cuda and D == 64:
        qkv_c = qkv_184.contiguous()
        c_c = clock_f32.contiguous()
        l_c = lambdas_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        q_out = torch.empty((B, H, T, 64), dtype=qkv_184.dtype, device=qkv_184.device)
        k_out = torch.empty((B, H, T, 64), dtype=qkv_184.dtype, device=qkv_184.device)
        v_out = torch.empty((B, H, T, 64), dtype=qkv_184.dtype, device=qkv_184.device)
        BLOCK_T = 32
        _fused_qkv_dekker_60_4_fwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            qkv_c,
            c_c,
            l_c,
            f_c,
            q_out,
            k_out,
            v_out,
            T=T,
            H=H,
            scale_q=scale_q,
            s_bf16=s_bf16,
            z_scale=z_scale,
            ROTARY=bool(rotary_enabled),
            SPLIT_BF16=bool(split_bf16),
            BLOCK_T=BLOCK_T,
        )
        return q_out, k_out, v_out

    q = qkv_184[:, :, :, :D_rot].transpose(1, 2)
    k = qkv_184[:, :, :, D_rot : 2 * D_rot].transpose(1, 2)
    v = qkv_184[:, :, :, 2 * D_rot :].transpose(1, 2)
    P_all = D // 2
    P_rot = D_rot // 2
    if rotary_enabled:
        angles = clock_f32.unsqueeze(-1) * inv_freq_f32[:P_all].to(clock_f32.dtype).view(1, 1, 1, P_all)
        cos_dt = torch.cos(angles).to(qkv_184.dtype)
        sin_dt = torch.sin(angles).to(qkv_184.dtype)
        q_c = apply_rotary_pre_cast(q, cos_dt[..., :P_rot], sin_dt[..., :P_rot], scale=scale_q)
        k_c = apply_rotary_pre_cast(k, cos_dt[..., :P_rot], sin_dt[..., :P_rot])
        v_c = apply_rotary_pre_cast(v, cos_dt, -sin_dt).contiguous()
    else:
        q_c = (q * scale_q).to(qkv_184.dtype)
        k_c = k.to(qkv_184.dtype)
        v_c = v.clone(memory_format=torch.contiguous_format)

    z_full = lambdas_f32.view(1, H, 1, 1) * clock_f32.unsqueeze(-1) * z_scale
    if split_bf16:
        z_hi_dt = z_full.to(torch.bfloat16)
        z_lo_dt = (z_full.float() - z_hi_dt.float()).to(torch.bfloat16)
    else:
        z_hi_dt = z_full.to(qkv_184.dtype)
        z_lo_dt = torch.zeros_like(z_hi_dt)
    s_dt = torch.full_like(z_hi_dt, s_bf16)
    q_out = torch.cat([q_c, -z_hi_dt, s_dt, -z_lo_dt, s_dt], dim=-1).contiguous()
    k_out = torch.cat([k_c, s_dt, z_hi_dt, s_dt, z_lo_dt], dim=-1).contiguous()
    return q_out, k_out, v_c


@_fused_qkv_dekker_60_4_fwd_op.register_fake
def _(
    qkv_184: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    rotary_enabled: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, C_tot = qkv_184.shape
    D = (C_tot + 8) // 3
    return (
        qkv_184.new_empty((B, H, T, D)),
        qkv_184.new_empty((B, H, T, D)),
        qkv_184.new_empty((B, H, T, D)),
    )


@torch.library.custom_op("sgr::fused_qkv_dekker_60_4_bwd", mutates_args=())
def _fused_qkv_dekker_60_4_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_184: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    rotary_enabled: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, C_tot = qkv_184.shape
    D = (C_tot + 8) // 3
    D_rot = D - 4
    scale_q = math.sqrt(D / D_rot)
    s_bf16 = float(torch.tensor(D ** 0.25, dtype=torch.bfloat16).item())
    z_scale = math.sqrt(D) / s_bf16

    if HAS_TRITON and qkv_184.is_cuda and D == 64:
        dq_c, dk_c, dv_c = dq.contiguous(), dk.contiguous(), dv.contiguous()
        qkv_c = qkv_184.contiguous()
        c_c = clock_f32.contiguous()
        l_c = lambdas_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        dqkv = torch.empty_like(qkv_c)
        dc = torch.empty_like(c_c)
        dlam = torch.zeros_like(l_c)
        BLOCK_T = 32
        _fused_qkv_dekker_60_4_bwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            dq_c,
            dk_c,
            dv_c,
            qkv_c,
            c_c,
            l_c,
            f_c,
            dqkv,
            dc,
            dlam,
            T=T,
            H=H,
            scale_q=scale_q,
            z_scale=z_scale,
            ROTARY=bool(rotary_enabled),
            BLOCK_T=BLOCK_T,
        )
        return dqkv, dc, dlam

    w_dtype = torch.float64 if qkv_184.dtype == torch.float64 else torch.float32
    P_all = D // 2
    P_rot = D_rot // 2
    q = qkv_184[:, :, :, :D_rot].transpose(1, 2).to(w_dtype)
    k = qkv_184[:, :, :, D_rot : 2 * D_rot].transpose(1, 2).to(w_dtype)
    v = qkv_184[:, :, :, 2 * D_rot :].transpose(1, 2).to(w_dtype)
    dq_f, dk_f, dv_f = dq.to(w_dtype), dk.to(w_dtype), dv.to(w_dtype)
    c_w = clock_f32.to(w_dtype)
    lam_w = lambdas_f32.to(w_dtype)
    freq_w = inv_freq_f32.to(w_dtype)

    if rotary_enabled:
        angles = c_w.unsqueeze(-1) * freq_w[:P_all].view(1, 1, 1, P_all)
        cos_f, sin_f = torch.cos(angles), torch.sin(angles)
        cos_qk, sin_qk = cos_f[..., :P_rot], sin_f[..., :P_rot]

        q0, q1 = q[..., 0::2], q[..., 1::2]
        dqy0, dqy1 = dq_f[..., :D_rot:2], dq_f[..., 1:D_rot:2]
        qy0 = (q0 * cos_qk - q1 * sin_qk) * scale_q
        qy1 = (q0 * sin_qk + q1 * cos_qk) * scale_q
        dq0 = (dqy0 * cos_qk + dqy1 * sin_qk) * scale_q
        dq1 = (-dqy0 * sin_qk + dqy1 * cos_qk) * scale_q
        dq_bht = torch.stack([dq0, dq1], dim=-1).flatten(-2)

        k0, k1 = k[..., 0::2], k[..., 1::2]
        dky0, dky1 = dk_f[..., :D_rot:2], dk_f[..., 1:D_rot:2]
        ky0 = k0 * cos_qk - k1 * sin_qk
        ky1 = k0 * sin_qk + k1 * cos_qk
        dk0 = dky0 * cos_qk + dky1 * sin_qk
        dk1 = -dky0 * sin_qk + dky1 * cos_qk
        dk_bht = torch.stack([dk0, dk1], dim=-1).flatten(-2)

        v0, v1 = v[..., 0::2], v[..., 1::2]
        dvy0, dvy1 = dv_f[..., 0::2], dv_f[..., 1::2]
        vy0 = v0 * cos_f + v1 * sin_f
        vy1 = -v0 * sin_f + v1 * cos_f
        dv0 = dvy0 * cos_f - dvy1 * sin_f
        dv1 = dvy0 * sin_f + dvy1 * cos_f
        dv_bht = torch.stack([dv0, dv1], dim=-1).flatten(-2)

        dc_rot = (((dqy1 * qy0 - dqy0 * qy1) + (dky1 * ky0 - dky0 * ky1)) * freq_w[:P_rot].view(1, 1, 1, P_rot)).sum(
            dim=-1
        ) - ((dvy1 * vy0 - dvy0 * vy1) * freq_w[:P_all].view(1, 1, 1, P_all)).sum(dim=-1)
    else:
        dq_bht = dq_f[..., :D_rot] * scale_q
        dk_bht = dk_f[..., :D_rot]
        dv_bht = dv_f
        dc_rot = torch.zeros_like(c_w)

    dqkv_out = torch.cat([dq_bht.transpose(1, 2), dk_bht.transpose(1, 2), dv_bht.transpose(1, 2)], dim=-1).to(qkv_184.dtype)
    dz = -dq_f[..., D_rot] + dk_f[..., D_rot + 1]
    dc_out = dc_rot + dz * (lam_w.view(1, H, 1) * z_scale)
    dlam_out = (dz * c_w * z_scale).sum(dim=(0, 2))
    return dqkv_out.contiguous(), dc_out.to(clock_f32.dtype).contiguous(), dlam_out.to(lambdas_f32.dtype).contiguous()


@_fused_qkv_dekker_60_4_bwd_op.register_fake
def _(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_184: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    rotary_enabled: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(qkv_184, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, memory_format=torch.contiguous_format),
        torch.empty_like(lambdas_f32, memory_format=torch.contiguous_format),
    )


def _qkv_dekker_setup(ctx, inputs, output):
    qkv_184, clock_f32, lambdas_f32, inv_freq_f32, rotary_enabled = inputs
    ctx.save_for_backward(qkv_184, clock_f32, lambdas_f32, inv_freq_f32)
    ctx.rotary_enabled = bool(rotary_enabled)


def _qkv_dekker_bwd(ctx, dq, dk, dv):
    qkv_184, clock_f32, lambdas_f32, inv_freq_f32 = ctx.saved_tensors
    dqkv, dc, dlam = _fused_qkv_dekker_60_4_bwd_op(
        dq, dk, dv, qkv_184, clock_f32, lambdas_f32, inv_freq_f32, ctx.rotary_enabled
    )
    return dqkv, dc, dlam, None, None


_fused_qkv_dekker_60_4_fwd_op.register_autograd(_qkv_dekker_bwd, setup_context=_qkv_dekker_setup)


@torch.library.custom_op("sgr::fused_qkv_dekker_60_4_qk_fwd", mutates_args=())
def _fused_qkv_dekker_60_4_qk_fwd_op(
    qkv_184: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K-only clock rotary + 4-channel Dekker decay packing (leaves V unrotated for B3-min ablation)."""
    B, T, H, C_tot = qkv_184.shape
    D = (C_tot + 8) // 3
    D_rot = D - 4
    scale_q = math.sqrt(D / D_rot)
    s_bf16 = float(torch.tensor(D ** 0.25, dtype=torch.bfloat16).item())
    z_scale = math.sqrt(D) / s_bf16
    split_bf16 = qkv_184.dtype == torch.bfloat16

    if HAS_TRITON and qkv_184.is_cuda and D == 64:
        qkv_c = qkv_184.contiguous()
        c_c = clock_f32.contiguous()
        l_c = lambdas_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        q_out = torch.empty((B, H, T, 64), dtype=qkv_184.dtype, device=qkv_184.device)
        k_out = torch.empty((B, H, T, 64), dtype=qkv_184.dtype, device=qkv_184.device)
        v_out = torch.empty((B, H, T, 64), dtype=qkv_184.dtype, device=qkv_184.device)
        BLOCK_T = 32
        _fused_qkv_dekker_60_4_fwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            qkv_c,
            c_c,
            l_c,
            f_c,
            q_out,
            k_out,
            v_out,
            T=T,
            H=H,
            scale_q=scale_q,
            s_bf16=s_bf16,
            z_scale=z_scale,
            ROTARY=True,
            SPLIT_BF16=bool(split_bf16),
            BLOCK_T=BLOCK_T,
            V_ROTARY=False,
        )
        return q_out, k_out, v_out

    q = qkv_184[:, :, :, :D_rot].transpose(1, 2)
    k = qkv_184[:, :, :, D_rot : 2 * D_rot].transpose(1, 2)
    v = qkv_184[:, :, :, 2 * D_rot :].transpose(1, 2)
    P_rot = D_rot // 2
    angles = clock_f32.unsqueeze(-1) * inv_freq_f32[:P_rot].to(clock_f32.dtype).view(1, 1, 1, P_rot)
    cos_dt = torch.cos(angles).to(qkv_184.dtype)
    sin_dt = torch.sin(angles).to(qkv_184.dtype)
    q_c = apply_rotary_pre_cast(q, cos_dt, sin_dt, scale=scale_q)
    k_c = apply_rotary_pre_cast(k, cos_dt, sin_dt)
    v_c = v.clone(memory_format=torch.contiguous_format)

    z_full = lambdas_f32.view(1, H, 1, 1) * clock_f32.unsqueeze(-1) * z_scale
    if split_bf16:
        z_hi_dt = z_full.to(torch.bfloat16)
        z_lo_dt = (z_full.float() - z_hi_dt.float()).to(torch.bfloat16)
    else:
        z_hi_dt = z_full.to(qkv_184.dtype)
        z_lo_dt = torch.zeros_like(z_hi_dt)
    s_dt = torch.full_like(z_hi_dt, s_bf16)
    q_out = torch.cat([q_c, -z_hi_dt, s_dt, -z_lo_dt, s_dt], dim=-1).contiguous()
    k_out = torch.cat([k_c, s_dt, z_hi_dt, s_dt, z_lo_dt], dim=-1).contiguous()
    return q_out, k_out, v_c


@_fused_qkv_dekker_60_4_qk_fwd_op.register_fake
def _(
    qkv_184: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, C_tot = qkv_184.shape
    D = (C_tot + 8) // 3
    return (
        qkv_184.new_empty((B, H, T, D)),
        qkv_184.new_empty((B, H, T, D)),
        qkv_184.new_empty((B, H, T, D)),
    )


@torch.library.custom_op("sgr::fused_qkv_dekker_60_4_qk_bwd", mutates_args=())
def _fused_qkv_dekker_60_4_qk_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_184: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, C_tot = qkv_184.shape
    D = (C_tot + 8) // 3
    D_rot = D - 4
    scale_q = math.sqrt(D / D_rot)
    s_bf16 = float(torch.tensor(D ** 0.25, dtype=torch.bfloat16).item())
    z_scale = math.sqrt(D) / s_bf16

    if HAS_TRITON and qkv_184.is_cuda and D == 64:
        dq_c, dk_c, dv_c = dq.contiguous(), dk.contiguous(), dv.contiguous()
        qkv_c = qkv_184.contiguous()
        c_c = clock_f32.contiguous()
        l_c = lambdas_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        dqkv = torch.empty_like(qkv_c)
        dc = torch.empty_like(c_c)
        dlam = torch.zeros_like(l_c)
        BLOCK_T = 32
        _fused_qkv_dekker_60_4_bwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            dq_c,
            dk_c,
            dv_c,
            qkv_c,
            c_c,
            l_c,
            f_c,
            dqkv,
            dc,
            dlam,
            T=T,
            H=H,
            scale_q=scale_q,
            z_scale=z_scale,
            ROTARY=True,
            BLOCK_T=BLOCK_T,
            V_ROTARY=False,
        )
        return dqkv, dc, dlam

    w_dtype = torch.float64 if qkv_184.dtype == torch.float64 else torch.float32
    P_rot = D_rot // 2
    q = qkv_184[:, :, :, :D_rot].transpose(1, 2).to(w_dtype)
    k = qkv_184[:, :, :, D_rot : 2 * D_rot].transpose(1, 2).to(w_dtype)
    dq_f, dk_f, dv_f = dq.to(w_dtype), dk.to(w_dtype), dv.to(w_dtype)
    c_w = clock_f32.to(w_dtype)
    lam_w = lambdas_f32.to(w_dtype)
    freq_w = inv_freq_f32.to(w_dtype)

    angles = c_w.unsqueeze(-1) * freq_w[:P_rot].view(1, 1, 1, P_rot)
    cos_qk, sin_qk = torch.cos(angles), torch.sin(angles)

    q0, q1 = q[..., 0::2], q[..., 1::2]
    dqy0, dqy1 = dq_f[..., :D_rot:2], dq_f[..., 1:D_rot:2]
    qy0 = (q0 * cos_qk - q1 * sin_qk) * scale_q
    qy1 = (q0 * sin_qk + q1 * cos_qk) * scale_q
    dq0 = (dqy0 * cos_qk + dqy1 * sin_qk) * scale_q
    dq1 = (-dqy0 * sin_qk + dqy1 * cos_qk) * scale_q
    dq_bht = torch.stack([dq0, dq1], dim=-1).flatten(-2)

    k0, k1 = k[..., 0::2], k[..., 1::2]
    dky0, dky1 = dk_f[..., :D_rot:2], dk_f[..., 1:D_rot:2]
    ky0 = k0 * cos_qk - k1 * sin_qk
    ky1 = k0 * sin_qk + k1 * cos_qk
    dk0 = dky0 * cos_qk + dky1 * sin_qk
    dk1 = -dky0 * sin_qk + dky1 * cos_qk
    dk_bht = torch.stack([dk0, dk1], dim=-1).flatten(-2)

    dc_rot = (((dqy1 * qy0 - dqy0 * qy1) + (dky1 * ky0 - dky0 * ky1)) * freq_w[:P_rot].view(1, 1, 1, P_rot)).sum(
        dim=-1
    )
    dqkv_out = torch.cat([dq_bht.transpose(1, 2), dk_bht.transpose(1, 2), dv_f.transpose(1, 2)], dim=-1).to(
        qkv_184.dtype
    )
    dz = -dq_f[..., D_rot] + dk_f[..., D_rot + 1]
    dc_out = dc_rot + dz * (lam_w.view(1, H, 1) * z_scale)
    dlam_out = (dz * c_w * z_scale).sum(dim=(0, 2))
    return dqkv_out.contiguous(), dc_out.to(clock_f32.dtype).contiguous(), dlam_out.to(lambdas_f32.dtype).contiguous()


@_fused_qkv_dekker_60_4_qk_bwd_op.register_fake
def _(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_184: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(qkv_184, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, memory_format=torch.contiguous_format),
        torch.empty_like(lambdas_f32, memory_format=torch.contiguous_format),
    )


def _qkv_dekker_qk_setup(ctx, inputs, output):
    qkv_184, clock_f32, lambdas_f32, inv_freq_f32 = inputs
    ctx.save_for_backward(qkv_184, clock_f32, lambdas_f32, inv_freq_f32)


def _qkv_dekker_qk_bwd(ctx, dq, dk, dv):
    qkv_184, clock_f32, lambdas_f32, inv_freq_f32 = ctx.saved_tensors
    dqkv, dc, dlam = _fused_qkv_dekker_60_4_qk_bwd_op(dq, dk, dv, qkv_184, clock_f32, lambdas_f32, inv_freq_f32)
    return dqkv, dc, dlam, None


_fused_qkv_dekker_60_4_qk_fwd_op.register_autograd(_qkv_dekker_qk_bwd, setup_context=_qkv_dekker_qk_setup)


@torch.library.custom_op("sgr::fused_out_rotary_btd_fwd", mutates_args=())
def _fused_out_rotary_btd_fwd_op(
    attn_out: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> torch.Tensor:
    B, H, T, D = attn_out.shape
    if HAS_TRITON and attn_out.is_cuda and D == 64:
        x_c = attn_out.contiguous()
        c_c = clock_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        y = torch.empty((B, T, H * D), dtype=attn_out.dtype, device=attn_out.device)
        BLOCK_T = 32
        _fused_out_rotary_bthd_fwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            x_c, c_c, f_c, y, T=T, H=H, BLOCK_T=BLOCK_T
        )
        return y
    rot = fused_clock_rotary(attn_out, clock_f32, inv_freq_f32, sign=1.0)
    return rot.transpose(1, 2).contiguous().view(B, T, H * D)


@_fused_out_rotary_btd_fwd_op.register_fake
def _(attn_out: torch.Tensor, clock_f32: torch.Tensor, inv_freq_f32: torch.Tensor) -> torch.Tensor:
    B, H, T, D = attn_out.shape
    return attn_out.new_empty((B, T, H * D))


@torch.library.custom_op("sgr::fused_out_rotary_btd_bwd", mutates_args=())
def _fused_out_rotary_btd_bwd_op(
    dy_btd: torch.Tensor,
    attn_out: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, T, D = attn_out.shape
    if HAS_TRITON and attn_out.is_cuda and D == 64:
        dy_c = dy_btd.contiguous()
        x_c = attn_out.contiguous()
        c_c = clock_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        dx = torch.empty_like(x_c)
        dc = torch.empty_like(c_c)
        BLOCK_T = 32
        _fused_out_rotary_bthd_bwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            dy_c, x_c, c_c, f_c, dx, dc, T=T, H=H, BLOCK_T=BLOCK_T
        )
        return dx, dc
    dy_bhtd = dy_btd.view(B, T, H, D).transpose(1, 2).contiguous()
    return _clock_rotary_bwd_op(dy_bhtd, attn_out, clock_f32, inv_freq_f32, 1.0, 1.0)


@_fused_out_rotary_btd_bwd_op.register_fake
def _(
    dy_btd: torch.Tensor,
    attn_out: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(attn_out, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, memory_format=torch.contiguous_format),
    )


def _out_btd_setup(ctx, inputs, output):
    attn_out, clock_f32, inv_freq_f32 = inputs
    ctx.save_for_backward(attn_out, clock_f32, inv_freq_f32)


def _out_btd_bwd(ctx, dy_btd):
    attn_out, clock_f32, inv_freq_f32 = ctx.saved_tensors
    dx, dc = _fused_out_rotary_btd_bwd_op(dy_btd, attn_out, clock_f32, inv_freq_f32)
    return dx, dc, None


_fused_out_rotary_btd_fwd_op.register_autograd(_out_btd_bwd, setup_context=_out_btd_setup)


@torch.library.custom_op("sgr::clock_rotary_fwd", mutates_args=())
def _clock_rotary_fwd_op(
    x: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    sign: float,
    scale: float,
) -> torch.Tensor:
    if HAS_TRITON and x.is_cuda:
        x_c = x.contiguous()
        c_c = clock_f32.contiguous()
        P = x_c.shape[-1] // 2
        f_c = inv_freq_f32[:P].contiguous()
        y = torch.empty_like(x_c)
        N_ROWS = c_c.numel()
        BLOCK_R = 32
        BLOCK_P = triton.next_power_of_2(P)
        _clock_rotary_fwd_kernel[(triton.cdiv(N_ROWS, BLOCK_R),)](
            x_c, c_c, f_c, y, N_ROWS=N_ROWS, sign=float(sign), scale=float(scale), P=P, BLOCK_R=BLOCK_R, BLOCK_P=BLOCK_P
        )
        return y
    P = x.shape[-1] // 2
    angles = (sign * clock_f32.unsqueeze(-1)) * inv_freq_f32[:P].view(1, 1, 1, P)
    return apply_rotary_pre_cast(x, torch.cos(angles).to(x.dtype), torch.sin(angles).to(x.dtype), scale=scale).contiguous()


@_clock_rotary_fwd_op.register_fake
def _(x: torch.Tensor, clock_f32: torch.Tensor, inv_freq_f32: torch.Tensor, sign: float, scale: float) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("sgr::clock_rotary_bwd", mutates_args=())
def _clock_rotary_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    sign: float,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if HAS_TRITON and x.is_cuda:
        dy_c = dy.contiguous()
        x_c = x.contiguous()
        c_c = clock_f32.contiguous()
        P = x_c.shape[-1] // 2
        f_c = inv_freq_f32[:P].contiguous()
        dx = torch.empty_like(x_c)
        dc = torch.empty_like(c_c)
        N_ROWS = c_c.numel()
        BLOCK_R = 32
        BLOCK_P = triton.next_power_of_2(P)
        _clock_rotary_bwd_kernel[(triton.cdiv(N_ROWS, BLOCK_R),)](
            dy_c, x_c, c_c, f_c, dx, dc, N_ROWS=N_ROWS, sign=float(sign), scale=float(scale), P=P, BLOCK_R=BLOCK_R, BLOCK_P=BLOCK_P
        )
        return dx, dc
    P = x.shape[-1] // 2
    angles = (sign * clock_f32.unsqueeze(-1)) * inv_freq_f32[:P].view(1, 1, 1, P)
    cos_f = torch.cos(angles)
    sin_f = torch.sin(angles)
    x0, x1 = x[..., 0::2].float(), x[..., 1::2].float()
    dy0, dy1 = dy[..., 0::2].float(), dy[..., 1::2].float()
    y0 = (x0 * cos_f - x1 * sin_f) * scale
    y1 = (x0 * sin_f + x1 * cos_f) * scale
    dx0 = (dy0 * cos_f + dy1 * sin_f) * scale
    dx1 = (-dy0 * sin_f + dy1 * cos_f) * scale
    dx = torch.stack([dx0, dx1], dim=-1).flatten(-2).to(x.dtype).contiguous()
    dc = ((dy1 * y0 - dy0 * y1) * (sign * inv_freq_f32[:P].view(1, 1, 1, P))).sum(dim=-1)
    return dx, dc.to(clock_f32.dtype).contiguous()


@_clock_rotary_bwd_op.register_fake
def _(
    dy: torch.Tensor,
    x: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    sign: float,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, memory_format=torch.contiguous_format),
    )


def _clock_rotary_setup_context(ctx, inputs, output):
    x, clock_f32, inv_freq_f32, sign, scale = inputs
    ctx.save_for_backward(x, clock_f32, inv_freq_f32)
    ctx.sign = sign
    ctx.scale = scale


def _clock_rotary_backward(ctx, grad_out):
    x, clock_f32, inv_freq_f32 = ctx.saved_tensors
    dx, dc = _clock_rotary_bwd_op(grad_out, x, clock_f32, inv_freq_f32, ctx.sign, ctx.scale)
    return dx, dc, None, None, None


_clock_rotary_fwd_op.register_autograd(_clock_rotary_backward, setup_context=_clock_rotary_setup_context)


def fused_clock_rotary(
    x: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    sign: float = 1.0,
    scale: float = 1.0,
) -> torch.Tensor:
    """In-register Triton rotary transform avoiding all `(B, H, T, D/2)` HBM trig allocations."""
    return _clock_rotary_fwd_op(x, clock_f32, inv_freq_f32, float(sign), float(scale))


def apply_rotary_pre_cast(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    """Apply 2D planar rotations using pre-cast `cos, sin` in `x.dtype` (fuses cleanly under Inductor)."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    if scale != 1.0:
        out_even = (x_even * cos - x_odd * sin) * scale
        out_odd = (x_even * sin + x_odd * cos) * scale
    else:
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


def apply_rotary_fp32_trig(x: torch.Tensor, cos_f32: torch.Tensor, sin_f32: torch.Tensor) -> torch.Tensor:
    """Apply 2D planar rotations with fp32 trig tables cast cleanly to x.dtype (`bf16`/`fp32`)."""
    return apply_rotary_pre_cast(x, cos_f32.to(x.dtype), sin_f32.to(x.dtype))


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

    # Legacy single-channel clamp used in v2_spiral_qkv / flash_scalar_forget (superseded by unclamped Dekker 60+4)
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


def flash_spiral_sdpa_in_place_64_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v_rot: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    cum_clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
) -> torch.Tensor:
    """Deprecated legacy v0.2 `d_head = 64` helical SDPA helper (superseded by `_fused_qkv_62_2_fwd_op` / `_fused_qkv_dekker_60_4_fwd_op`)."""
    import warnings

    warnings.warn(
        "flash_spiral_sdpa_in_place_64_fused is deprecated; use _fused_qkv_62_2_fwd_op or _fused_qkv_dekker_60_4_fwd_op.",
        DeprecationWarning,
        stacklevel=2,
    )
    _, H, _, D = q.shape
    D_rot = D - 2
    scale_fix = math.sqrt(D / D_rot)
    s = D ** 0.25

    q_rot = fused_clock_rotary(q[..., :D_rot], cum_clock_f32, inv_freq_f32, sign=1.0, scale=scale_fix)
    k_rot = fused_clock_rotary(k[..., :D_rot], cum_clock_f32, inv_freq_f32, sign=1.0, scale=1.0)

    lam_c = (lambdas_f32.view(1, H, 1, 1) * cum_clock_f32.unsqueeze(-1) * s).clamp(max=8000.0).to(q.dtype)
    ones_dt = torch.full_like(lam_c, s)

    q_64 = torch.cat([q_rot, -lam_c, ones_dt], dim=-1)
    k_64 = torch.cat([k_rot, ones_dt, lam_c], dim=-1)
    return F.scaled_dot_product_attention(q_64, k_64, v_rot, is_causal=True)


def flex_spiral_sdpa_64(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    cum_clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
) -> torch.Tensor:
    """Native `d_head = 64` PyTorch `flex_attention` with in-SRAM `-lambda_h*(C_m - C_n)` score_mod."""
    if not HAS_FLEX_ATTN or not q_rot.is_cuda:
        return flash_spiral_sdpa_aligned(q_rot, k_rot, v_rot, cum_clock_f32, lambdas_f32)
    T = q_rot.shape[2]
    block_mask, flex_fn = _get_flex_causal_mask_and_fn(T, q_rot.device)
    scaled_q = lambdas_f32.view(1, -1, 1) * cum_clock_f32
    scaled_kv = scaled_q.clone()

    def _spiral_score_mod(score, b, h, q_idx, kv_idx):
        return score - (scaled_q[b, h, q_idx] - scaled_kv[b, h, kv_idx])

    is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    fn = flex_attention if is_compiling else flex_fn
    return fn(q_rot, k_rot, v_rot, score_mod=_spiral_score_mod, block_mask=block_mask)


class FastEMANoveltyGate(nn.Module):
    """Chunked/Triton O(T) causal EMA cosine-novelty gate safe under bf16 autocast.

    Supports:
      - `mode='ema'` (default): pure EMA cosine novelty `g = tanh(kappa * novelty)` (100% backward-compatible).
      - `mode='v21_floor'`: co-indexed descending `gamma`, smooth `1e-3` `S_{t-1}` norm, and unclamped learnable
        syntactic floor `g = eps + (1 - eps) * tanh(kappa * novelty)` (`eps in (0, 1)`).
      - `mode='v21_rolesplit'`: hard-masks `eps_h == 0` on `n_zero_floor` near-NoPE long-horizon vault heads (`h < H//4`)
        while uncapping multi-timescale discourse + syntactic ruler heads (`init_eps` up to `0.85`).
      - `mode='hybrid'`: co-indexed EMA novelty + contextual residual linear gate
        `g = sigmoid(a_h * novelty + w_h^T x_t + b_h)`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_gate: int = 32,
        max_gamma: float = 0.92,
        mode: str = "ema",
        n_zero_floor_override: Optional[int] = None,
        min_eps_nonvault: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if mode not in ("ema", "v21_floor", "v21_rolesplit", "hybrid"):
            raise ValueError(f"Unknown FastEMANoveltyGate mode: {mode!r}")
        self.n_heads = n_heads
        self.d_gate = d_gate
        self.max_gamma = max_gamma
        self.mode = mode
        if mode == "v21_rolesplit":
            self.n_zero_floor = (
                int(n_zero_floor_override)
                if n_zero_floor_override is not None
                else (max(1, n_heads // 4) if n_heads > 1 else 0)
            )
        else:
            self.n_zero_floor = 0
        self.u_proj = nn.Linear(d_model, n_heads * d_gate, bias=False)
        if min_eps_nonvault is not None:
            self.register_buffer("min_eps_nonvault", min_eps_nonvault.detach().clone().float(), persistent=False)
        else:
            self.register_buffer("min_eps_nonvault", None, persistent=False)

        if mode == "ema":
            init_gammas = torch.linspace(0.18, max_gamma * 0.93, steps=n_heads) if n_heads > 1 else torch.tensor([0.5])
        elif mode == "v21_rolesplit":
            init_gammas = torch.linspace(max_gamma * 0.95, 0.18, steps=n_heads) if n_heads > 1 else torch.tensor([0.70])
        else:
            # Co-index slow discourse EMA (h=0) with gentlest helical decay & lowest floor, up to fast ruler (h=H-1)
            init_gammas = torch.linspace(max_gamma * 0.94, 0.18, steps=n_heads) if n_heads > 1 else torch.tensor([0.70])
        scaled = (init_gammas / max_gamma).clamp(1e-3, 1.0 - 1e-3)
        self.gamma_logit = nn.Parameter(torch.log(scaled / (1.0 - scaled)))

        if mode == "hybrid":
            self.nov_scale = nn.Parameter(torch.full((n_heads,), 2.0))
            self.res_gate = nn.Linear(d_model, n_heads, bias=True)
            if not self.res_gate.bias.is_meta:
                with torch.no_grad():
                    init_b = torch.linspace(-3.5, 2.0, steps=n_heads) if n_heads > 1 else torch.tensor([-0.5])
                    self.res_gate.bias.copy_(init_b.to(device=self.res_gate.bias.device, dtype=self.res_gate.bias.dtype))
        else:
            target_kappa = math.atanh(0.60 if mode == "ema" else 0.65)
            self.alpha = nn.Parameter(torch.full((n_heads,), math.log(math.exp(target_kappa) - 1.0)))
            if mode == "v21_floor":
                init_eps = (
                    torch.logspace(math.log10(0.002), math.log10(0.85), steps=n_heads)
                    if n_heads > 1
                    else torch.tensor([0.02])
                )
                e_clamped = init_eps.clamp(1e-4, 1.0 - 1e-4)
                self.eps_logit = nn.Parameter(torch.log(e_clamped / (1.0 - e_clamped)))
            elif mode == "v21_rolesplit":
                n_floored = n_heads - self.n_zero_floor
                if n_floored <= 0:
                    self.register_parameter("eps_logit", None)
                elif self.min_eps_nonvault is not None:
                    self.eps_logit = nn.Parameter(torch.full((n_floored,), -2.0))
                else:
                    if n_floored == 1:
                        init_eps = torch.tensor([0.85 if n_heads > 1 else 0.02])
                    elif n_floored == 2:
                        init_eps = torch.tensor([0.02, 0.85])
                    else:
                        disc = torch.logspace(math.log10(0.004), math.log10(0.045), steps=n_floored - 2)
                        init_eps = torch.cat([disc, torch.tensor([0.35, 0.85])], dim=0)
                    e_clamped = init_eps.clamp(1e-4, 1.0 - 1e-4)
                    self.eps_logit = nn.Parameter(torch.log(e_clamped / (1.0 - e_clamped)))

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        ret = super()._apply(*args, **kwargs)
        if self.min_eps_nonvault is not None:
            self.min_eps_nonvault = self.min_eps_nonvault.to(dtype=torch.float32)
        return ret

    def get_gammas(self) -> torch.Tensor:
        return self.max_gamma * torch.sigmoid(self.gamma_logit.float())

    def get_epsilons(self) -> Optional[torch.Tensor]:
        if self.mode == "v21_floor":
            return torch.sigmoid(self.eps_logit.float())
        if self.mode == "v21_rolesplit":
            if self.eps_logit is None:
                return torch.zeros(self.n_heads, device=self.gamma_logit.device, dtype=torch.float32)
            raw_sig = torch.sigmoid(self.eps_logit.float())
            if self.min_eps_nonvault is not None:
                floored = self.min_eps_nonvault + (1.0 - self.min_eps_nonvault) * raw_sig
            else:
                floored = raw_sig
            if self.n_zero_floor > 0:
                zeros = torch.zeros(self.n_zero_floor, device=floored.device, dtype=floored.dtype)
                return torch.cat([zeros, floored], dim=0)
            return floored
        return None

    def forward(
        self,
        x: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        need_log_decay: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Return fp32 gate ticks g (B, H, T), optional fp32 log(1 - g), and last_state (B, H, D_g)."""
        B, T, _ = x.shape
        H, Dg = self.n_heads, self.d_gate
        u = self.u_proj(x).view(B, T, H, Dg).transpose(1, 2)
        use_bf16_tc = x.is_cuda and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled())
        u_f = F.normalize(u.float(), p=2.0, dim=-1, eps=1e-8)
        gammas = self.get_gammas()  # (H,) fp32

        if prev_state is None:
            scan_in = u_f.to(torch.bfloat16) if use_bf16_tc else u_f
            s_prev, last_state_raw = fast_ema_prev_scan(scan_in, gammas, fast_bf16_intra=use_bf16_tc)
            last_state = last_state_raw.float()
        elif T == 1:
            g_step = gammas.view(1, H, 1)
            cur = prev_state.float()
            s_prev = cur.unsqueeze(2)
            last_state = g_step * cur + (1.0 - g_step) * u_f[:, :, 0, :]
        else:
            # Linear superposition: S_{t-1}(u; S_init) = S_{t-1}(u; 0) + gamma^t * S_init (zero Python loop!)
            scan_in = u_f.to(torch.bfloat16) if use_bf16_tc else u_f
            s_zero, last_zero = fast_ema_prev_scan(scan_in, gammas, fast_bf16_intra=use_bf16_tc)
            t_idx = torch.arange(T, device=x.device, dtype=torch.float32).view(1, 1, T, 1)
            log_g = torch.log(gammas.clamp(1e-7, 1.0 - 1e-7)).view(1, H, 1, 1)
            init_f = prev_state.float()
            s_prev = s_zero.float() + torch.exp(log_g * t_idx) * init_f.unsqueeze(2)
            last_state = last_zero.float() + torch.exp(log_g.squeeze(-1) * float(T)) * init_f

        if self.mode == "ema":
            s_prev_norm = F.normalize(s_prev.float(), p=2.0, dim=-1, eps=1e-8)
        else:
            # Smooth soft-norm (delta=1e-3) bounds near-origin antipodal Jacobian to <= 1e3
            s_f = s_prev.float()
            s_prev_norm = s_f * torch.rsqrt(s_f.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        cos_sim = (u_f * s_prev_norm).sum(dim=-1)
        novelty = (1.0 - cos_sim).clamp(min=0.0, max=2.0)

        if self.mode == "hybrid":
            res_logit = self.res_gate(x).float().transpose(1, 2)
            logits_g = self.nov_scale.float().view(1, H, 1) * novelty + res_logit
            g = torch.sigmoid(logits_g)
            log_one_minus_g = (-F.softplus(logits_g)) if need_log_decay else None
            return g, log_one_minus_g, last_state

        kappa = F.softplus(self.alpha.float()).view(1, H, 1)
        scaled = kappa * novelty
        tanh_g = torch.tanh(scaled)  # fp32 in [0, 1)
        if self.mode in ("v21_floor", "v21_rolesplit"):
            eps_vec = self.get_epsilons()
            assert eps_vec is not None
            eps = eps_vec.view(1, H, 1)
            g = eps + (1.0 - eps) * tanh_g
            log_one_minus_g = (
                torch.log((1.0 - eps).clamp(min=1e-8)) + math.log(2.0) - F.softplus(2.0 * scaled)
                if need_log_decay
                else None
            )
        else:
            g = tanh_g
            log_one_minus_g = (math.log(2.0) - F.softplus(2.0 * scaled)) if need_log_decay else None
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

    P2FLOOR_EMA_ARMS = (
        "v21_rolesplit_qk_p2floor_60_4",
        "v21_rolesplit_qk_p2floor_2v_60_4",
    )

    P2FLOOR_UNARY_ARMS = (
        "unary_rolesplit_qk_p2floor_60_4",
        "unary_rolesplit_qk_p2floor_2v_60_4",
    )

    P2FLOOR_ARMS = P2FLOOR_EMA_ARMS + P2FLOOR_UNARY_ARMS

    DEKKER_60_4_ARMS = (
        "v2_spiral_dekker_60_4",
        "v21_floor_dekker_60_4",
        "v21_rolesplit_dekker_60_4",
        "v21_rolesplit_dekker_qk_60_4",
        "v21_rolesplit_dekker_qk_sink_60_4",
        "v21_rolesplit_qk_p2floor_60_4",
        "v21_rolesplit_qk_p2floor_2v_60_4",
        "hybrid_dekker_60_4",
        "unary_spiral_dekker_60_4",
        "unary_multibias_dekker_60_4",
        "unary_multibias_dekker_qk_60_4",
        "unary_multibias_dekker_qk_sink_60_4",
        "unary_rolesplit_qk_p2floor_60_4",
        "unary_rolesplit_qk_p2floor_2v_60_4",
        "static_hetero_dekker_60_4",
        "static_hetero_dekker_qk_60_4",
        "fox_dekker_scalar",
        "selective_rope_fox_dekker_60_4",
    )

    EMA_DEKKER_60_4_ARMS = (
        "v2_spiral_dekker_60_4",
        "v21_floor_dekker_60_4",
        "v21_rolesplit_dekker_60_4",
        "v21_rolesplit_dekker_qk_60_4",
        "v21_rolesplit_dekker_qk_sink_60_4",
        "v21_rolesplit_qk_p2floor_60_4",
        "v21_rolesplit_qk_p2floor_2v_60_4",
        "hybrid_dekker_60_4",
    )

    QK_ONLY_DEKKER_60_4_ARMS = (
        "v21_rolesplit_dekker_qk_60_4",
        "v21_rolesplit_dekker_qk_sink_60_4",
        "v21_rolesplit_qk_p2floor_60_4",
        "v21_rolesplit_qk_p2floor_2v_60_4",
        "unary_multibias_dekker_qk_60_4",
        "unary_multibias_dekker_qk_sink_60_4",
        "unary_rolesplit_qk_p2floor_60_4",
        "unary_rolesplit_qk_p2floor_2v_60_4",
        "static_hetero_dekker_qk_60_4",
        "selective_rope_fox_dekker_60_4",
    )

    SINK_CONSULT_DEKKER_60_4_ARMS = (
        "v21_rolesplit_dekker_qk_sink_60_4",
        "unary_multibias_dekker_qk_sink_60_4",
    )

    VALID_ARMS = (
        "standard_rope",
        "standard_nope",
        "irope_3to1",
        "unary_gated_qk",
        "flash_scalar_forget",
        "fox_dekker_scalar",
        "selective_rope_fox_dekker_60_4",
        "state_gated_qkv",
        "v2_spiral_qkv",
        "v2_spiral_62_2",
        "v2_spiral_dekker_60_4",
        "v21_floor_dekker_60_4",
        "v21_rolesplit_dekker_60_4",
        "v21_rolesplit_dekker_qk_60_4",
        "v21_rolesplit_dekker_qk_sink_60_4",
        "v21_rolesplit_qk_p2floor_60_4",
        "v21_rolesplit_qk_p2floor_2v_60_4",
        "hybrid_dekker_60_4",
        "split_ema2_unary10_dekker_60_4",
        "split_ema2_rolesplit_60_4",
        "split_ema2_rolesplit_qk_60_4",
        "split_ema2_rolesplit_qk_sink_60_4",
        "split_ema2_rolesplit_qk_p2floor_60_4",
        "split_ema2_rolesplit_qk_p2floor_2v_60_4",
        "unary_spiral_dekker_60_4",
        "unary_multibias_dekker_60_4",
        "unary_multibias_dekker_qk_60_4",
        "unary_multibias_dekker_qk_sink_60_4",
        "unary_rolesplit_qk_p2floor_60_4",
        "unary_rolesplit_qk_p2floor_2v_60_4",
        "static_hetero_dekker_60_4",
        "static_hetero_dekker_qk_60_4",
        "fixed_spiral_62_2",
        "v2_spiral_flex",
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
        if arm == "irope_3to1":
            arm = "standard_rope"
        elif arm == "split_ema2_unary10_dekker_60_4":
            arm = "v21_floor_dekker_60_4"
        elif arm == "split_ema2_rolesplit_60_4":
            arm = "v21_rolesplit_dekker_60_4"
        elif arm == "split_ema2_rolesplit_qk_60_4":
            arm = "v21_rolesplit_dekker_qk_60_4"
        elif arm == "split_ema2_rolesplit_qk_sink_60_4":
            arm = "v21_rolesplit_dekker_qk_sink_60_4"
        elif arm == "split_ema2_rolesplit_qk_p2floor_60_4":
            arm = "v21_rolesplit_qk_p2floor_60_4"
        elif arm == "split_ema2_rolesplit_qk_p2floor_2v_60_4":
            arm = "v21_rolesplit_qk_p2floor_2v_60_4"
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert self.d_head % 2 == 0
        self.arm = arm
        self.rope_base = rope_base
        self.rope_scaling_mode: str = "none"
        self.rope_orig_max_len: int = 1024
        if arm in ("v21_rolesplit_qk_p2floor_2v_60_4", "unary_rolesplit_qk_p2floor_2v_60_4"):
            self.n_vault_heads = (max(1, n_heads // 6) if n_heads >= 6 else (1 if n_heads > 1 else 0))
        elif arm in (
            "v21_rolesplit_dekker_60_4",
            "unary_multibias_dekker_60_4",
            "v21_rolesplit_dekker_qk_60_4",
            "unary_multibias_dekker_qk_60_4",
            "v21_rolesplit_dekker_qk_sink_60_4",
            "unary_multibias_dekker_qk_sink_60_4",
            "v21_rolesplit_qk_p2floor_60_4",
            "unary_rolesplit_qk_p2floor_60_4",
            "static_hetero_dekker_60_4",
            "static_hetero_dekker_qk_60_4",
        ):
            self.n_vault_heads = max(1, n_heads // 4) if n_heads > 1 else 0
        else:
            self.n_vault_heads = 0
        self.vault_mscale: bool = False
        self.vault_orig_max_len: int = 1024
        self.vault_mscale_coeff: float = 0.1
        self.sink_log_scale: bool = False
        self.sink_orig_max_len: int = 1024
        self.sink_log_coeff: float = 1.0
        self.nope_mscale: bool = False
        self.nope_orig_max_len: int = 1024
        self.nope_mscale_beta: float = 0.1

        if arm in self.DEKKER_60_4_ARMS:
            assert self.d_head >= 8
            self.qkv = nn.Linear(d_model, n_heads * (3 * self.d_head - 8), bias=False)
        else:
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        if arm in ("state_gated_qkv", "v2_spiral_qkv", "v2_spiral_62_2", "v2_spiral_dekker_60_4", "v2_spiral_flex", "flash_scalar_forget"):
            max_g = 0.92 if arm != "state_gated_qkv" else 0.96
            self.ema_gate = FastEMANoveltyGate(d_model, n_heads, d_gate=d_gate_ema, max_gamma=max_g, mode="ema")
        elif arm == "v21_floor_dekker_60_4":
            self.ema_gate = FastEMANoveltyGate(d_model, n_heads, d_gate=d_gate_ema, max_gamma=0.92, mode="v21_floor")
        elif arm in ("v21_rolesplit_dekker_60_4", "v21_rolesplit_dekker_qk_60_4", "v21_rolesplit_dekker_qk_sink_60_4"):
            self.ema_gate = FastEMANoveltyGate(d_model, n_heads, d_gate=d_gate_ema, max_gamma=0.95, mode="v21_rolesplit")
        elif arm in self.P2FLOOR_EMA_ARMS:
            n_nv = n_heads - self.n_vault_heads
            min_eps_nv = (
                torch.logspace(math.log10(0.15), math.log10(0.55), steps=n_nv, dtype=torch.float32)
                if n_nv > 1
                else (torch.tensor([0.25], dtype=torch.float32) if n_nv == 1 else torch.empty(0, dtype=torch.float32))
            )
            self.ema_gate = FastEMANoveltyGate(
                d_model,
                n_heads,
                d_gate=d_gate_ema,
                max_gamma=0.95,
                mode="v21_rolesplit",
                n_zero_floor_override=self.n_vault_heads,
                min_eps_nonvault=min_eps_nv if n_nv > 0 else None,
            )
        elif arm == "hybrid_dekker_60_4":
            self.ema_gate = FastEMANoveltyGate(d_model, n_heads, d_gate=d_gate_ema, max_gamma=0.92, mode="hybrid")
        elif arm == "v2_full_qkv":
            self.gram_gate = FastGramSubspaceGate(d_model, n_heads, d_gate=d_gate_gram, max_gamma=0.90)
        elif arm in (
            "unary_gated_qk",
            "unary_spiral_dekker_60_4",
            "unary_multibias_dekker_60_4",
            "unary_multibias_dekker_qk_60_4",
            "unary_multibias_dekker_qk_sink_60_4",
            "unary_rolesplit_qk_p2floor_60_4",
            "unary_rolesplit_qk_p2floor_2v_60_4",
        ):
            self.unary_gate = nn.Linear(d_model, n_heads, bias=True)
            if arm in self.P2FLOOR_UNARY_ARMS:
                n_nv = n_heads - self.n_vault_heads
                min_eps_nv = (
                    torch.logspace(math.log10(0.15), math.log10(0.55), steps=n_nv, dtype=torch.float32)
                    if n_nv > 1
                    else (torch.tensor([0.25], dtype=torch.float32) if n_nv == 1 else torch.empty(0, dtype=torch.float32))
                )
                self.register_buffer("unary_min_eps_nv", min_eps_nv, persistent=False)
                if n_nv > 0:
                    self.unary_eps_logit = nn.Parameter(torch.full((n_nv,), -2.0))
                else:
                    self.register_parameter("unary_eps_logit", None)
        elif arm in ("static_hetero_dekker_60_4", "static_hetero_dekker_qk_60_4"):
            self.register_buffer("static_rates", torch.ones(n_heads, dtype=torch.float32), persistent=True)
        elif arm in ("fox_dekker_scalar", "selective_rope_fox_dekker_60_4"):
            self.fox_gate = nn.Linear(d_model, n_heads, bias=True)
            # Authentic Forgetting Transformer bias init: f_init in [0.82, 0.9985] (half-lives ~3.5 to ~460 tokens)
            if not self.fox_gate.bias.is_meta:
                with torch.no_grad():
                    self.fox_gate.bias.copy_(
                        torch.linspace(1.5, 6.5, steps=n_heads, device=self.fox_gate.bias.device, dtype=self.fox_gate.bias.dtype)
                    )
            self.register_buffer("ones_lambda", torch.ones(n_heads, dtype=torch.float32), persistent=False)
            if arm == "selective_rope_fox_dekker_60_4":
                # Faithful Movahedi et al. (ICLR 2026) Selective RoPE + phase gate (Section 4.3 Table 2 winning FoX arm)
                self.sel_pe_dim = (self.d_head - 4) // 2
                sel_rank = min(32, d_model)
                self.sel_phi_down = nn.Linear(d_model, sel_rank, bias=False)
                self.sel_phi_up = nn.Linear(sel_rank, n_heads * self.sel_pe_dim, bias=False)
                self.sel_phi_conv = nn.Conv1d(
                    n_heads * self.sel_pe_dim,
                    n_heads * self.sel_pe_dim,
                    kernel_size=4,
                    groups=n_heads * self.sel_pe_dim,
                    bias=False,
                )
                self.sel_phase_gate = nn.Linear(d_model, n_heads, bias=True)
                self._sel_s_bf16: float = float(torch.tensor(self.d_head ** 0.25, dtype=torch.bfloat16, device="cpu").item())

        if arm in self.SINK_CONSULT_DEKKER_60_4_ARMS:
            # Learned zero-value virtual sink logit per head (exact 14-bit Dekker encoding in channels d-3, d-1)
            # + query-conditioned head consult gate rho_{m,h} = sigmoid(w_h^T x_m + b_h).
            self.sink_logit = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))
            self.consult_gate = nn.Linear(d_model, n_heads, bias=True)
            self._sink_s_bf16: float = float(torch.tensor(self.d_head ** 0.25, dtype=torch.bfloat16, device="cpu").item())
            self._sink_u_scale: float = math.sqrt(float(self.d_head)) / self._sink_s_bf16

        if arm in self.P2FLOOR_ARMS:
            n_v = self.n_vault_heads
            n_nv = n_heads - n_v
            min_lam_nv = (
                torch.logspace(math.log10(0.012), math.log10(0.060), steps=n_nv, dtype=torch.float32)
                if n_nv > 1
                else (torch.tensor([0.02], dtype=torch.float32) if n_nv == 1 else torch.empty(0, dtype=torch.float32))
            )
            min_lam = torch.cat([torch.zeros(n_v, dtype=torch.float32), min_lam_nv], dim=0)
            self.register_buffer("min_lambda", min_lam, persistent=False)
            if arm in ("v21_rolesplit_qk_p2floor_2v_60_4", "unary_rolesplit_qk_p2floor_2v_60_4"):
                v_lams = torch.logspace(math.log10(0.0004), math.log10(0.0008), steps=n_v) if n_v > 1 else torch.full((n_v,), 0.0005)
            else:
                v_lams = torch.logspace(math.log10(0.0005), math.log10(0.0012), steps=n_v) if n_v > 1 else torch.full((n_v,), 0.0005)
            nv_extra = torch.logspace(math.log10(0.002), math.log10(0.006), steps=n_nv) if n_nv > 1 else torch.full((n_nv,), 0.003)
            init_extra = torch.cat([v_lams, nv_extra], dim=0)
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_extra)))
        elif arm in (
            "v21_rolesplit_dekker_60_4",
            "unary_multibias_dekker_60_4",
            "v21_rolesplit_dekker_qk_60_4",
            "unary_multibias_dekker_qk_60_4",
            "v21_rolesplit_dekker_qk_sink_60_4",
            "unary_multibias_dekker_qk_sink_60_4",
            "static_hetero_dekker_60_4",
            "static_hetero_dekker_qk_60_4",
        ):
            init_lams = (
                torch.logspace(math.log10(0.0005), math.log10(0.06), steps=n_heads)
                if n_heads > 1
                else torch.tensor([0.01])
            )
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))
        elif arm in (
            "v2_spiral_qkv",
            "v2_spiral_62_2",
            "v2_spiral_dekker_60_4",
            "v21_floor_dekker_60_4",
            "hybrid_dekker_60_4",
            "unary_spiral_dekker_60_4",
            "fixed_spiral_62_2",
            "v2_spiral_flex",
            "v2_full_qkv",
        ):
            init_lams = torch.logspace(math.log10(0.002), math.log10(0.08), steps=n_heads)
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))
        elif arm == "flash_scalar_forget":
            init_lams = torch.logspace(math.log10(0.02), math.log10(1.20), steps=n_heads)
            self.forget_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        ret = super()._apply(*args, **kwargs)
        self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        if hasattr(self, "ones_lambda") and self.ones_lambda is not None:
            self.ones_lambda = self.ones_lambda.to(dtype=torch.float32)
        if hasattr(self, "static_rates") and self.static_rates is not None:
            self.static_rates = self.static_rates.to(dtype=torch.float32)
        if hasattr(self, "min_lambda") and self.min_lambda is not None:
            self.min_lambda = self.min_lambda.to(dtype=torch.float32)
        if hasattr(self, "unary_min_eps_nv") and self.unary_min_eps_nv is not None:
            self.unary_min_eps_nv = self.unary_min_eps_nv.to(dtype=torch.float32)
        return ret

    def get_dekker_lambdas(self) -> torch.Tensor:
        if hasattr(self, "min_lambda") and self.min_lambda is not None:
            return self.min_lambda + F.softplus(self.spiral_eta.float())
        return F.softplus(self.spiral_eta.float())

    def get_unary_epsilons(self) -> Optional[torch.Tensor]:
        if self.arm not in self.P2FLOOR_UNARY_ARMS:
            return None
        if self.unary_eps_logit is None:
            return torch.zeros(self.n_heads, device=self.inv_freq.device, dtype=torch.float32)
        floored = self.unary_min_eps_nv + (1.0 - self.unary_min_eps_nv) * torch.sigmoid(self.unary_eps_logit.float())
        if self.n_vault_heads > 0:
            zeros = torch.zeros(self.n_vault_heads, device=floored.device, dtype=floored.dtype)
            return torch.cat([zeros, floored], dim=0)
        return floored

    def _compute_selective_rope_fox_qkv(
        self,
        x: torch.Tensor,
        qkv_184: torch.Tensor,
        cum_clock: Optional[torch.Tensor] = None,
        conv_state: Optional[torch.Tensor] = None,
        phi_offset: Optional[torch.Tensor] = None,
        return_cache: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Faithful Selective RoPE + phase gate (arXiv:2511.17388) + 14-bit Dekker FoX decay."""
        B, T, D = x.shape
        H, Dh = self.n_heads, self.d_head
        D_rot = Dh - 4
        P = self.sel_pe_dim
        scale_q = math.sqrt(Dh / D_rot)
        s_bf16 = self._sel_s_bf16
        z_scale = math.sqrt(Dh) / s_bf16
        split_bf16 = qkv_184.dtype == torch.bfloat16

        # 1. FoX real forget gate (14-bit Dekker channels 60:64)
        raw_logit = self.fox_gate(x).float().transpose(1, 2)
        neg_log_f = F.softplus(-raw_logit)  # -log(f_t) >= 0
        clock_fox = torch.cumsum(neg_log_f, dim=-1)
        if cum_clock is not None:
            clock_fox = cum_clock.unsqueeze(-1) + clock_fox
        diag_g = 1.0 - torch.sigmoid(raw_logit)

        # 2. Selective RoPE per-plane angles on 60 rotary channels
        x_h = F.normalize(x.float().view(B, T, H, Dh), p=2.0, dim=-1, eps=1e-6).reshape(B, T, D).to(x.dtype)
        phi_lin = self.sel_phi_up(self.sel_phi_down(x_h)).transpose(1, 2)  # (B, H*P, T)
        if conv_state is None:
            conv_in = F.pad(phi_lin, (3, 0))
        else:
            conv_in = torch.cat([conv_state.to(phi_lin.dtype), phi_lin], dim=-1)
        new_conv_state = conv_in[:, :, -3:].detach() if return_cache else None
        phi_conv = self.sel_phi_conv(conv_in)  # (B, H*P, T)
        pg = torch.sigmoid(self.sel_phase_gate(x).float()).transpose(1, 2)  # (B, H, T)
        phi = phi_conv.float().view(B, H, P, T).transpose(2, 3) * pg.unsqueeze(-1)  # (B, H, T, P)
        phi_tilde = torch.cumsum(phi, dim=2)
        if phi_offset is not None:
            phi_tilde = phi_tilde + phi_offset.unsqueeze(2)
        new_phi_offset = phi_tilde[:, :, -1, :].detach() if return_cache else None

        angles = phi_tilde * self.inv_freq[:P].view(1, 1, 1, P)
        cos_dt = torch.cos(angles).to(qkv_184.dtype)
        sin_dt = torch.sin(angles).to(qkv_184.dtype)

        q_raw = qkv_184[:, :, :, :D_rot].transpose(1, 2)
        k_raw = qkv_184[:, :, :, D_rot : 2 * D_rot].transpose(1, 2)
        v_out = qkv_184[:, :, :, 2 * D_rot :].transpose(1, 2).contiguous()
        q_rot = apply_rotary_pre_cast(q_raw, cos_dt, sin_dt, scale=scale_q)
        k_rot = apply_rotary_pre_cast(k_raw, cos_dt, sin_dt)

        z_full = clock_fox.unsqueeze(-1) * z_scale
        if split_bf16:
            z_hi_dt = z_full.to(torch.bfloat16)
            z_lo_dt = (z_full.float() - z_hi_dt.float()).to(torch.bfloat16)
        else:
            z_hi_dt = z_full.to(qkv_184.dtype)
            z_lo_dt = torch.zeros_like(z_hi_dt)
        s_dt = torch.full_like(z_hi_dt, s_bf16)
        q_64 = torch.cat([q_rot, -z_hi_dt, s_dt, -z_lo_dt, s_dt], dim=-1).contiguous()
        k_64 = torch.cat([k_rot, s_dt, z_hi_dt, s_dt, z_lo_dt], dim=-1).contiguous()
        return q_64, k_64, v_out, clock_fox, diag_g, new_conv_state, new_phi_offset

    def prepare_dekker_qkv_for_eval(
        self,
        x: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
        Optional[Tuple[torch.Tensor, torch.Tensor]],
        Optional[torch.Tensor],
    ]:
        """Single-source-of-truth Dekker QKV preparation for evaluation audits (C1b/D2a/D2b)."""
        B, T, _ = x.shape
        assert self.arm in self.DEKKER_60_4_ARMS
        qkv_184 = self.qkv(x).view(B, T, self.n_heads, 3 * self.d_head - 8)
        v_rot_on = self.arm not in self.QK_ONLY_DEKKER_60_4_ARMS
        if self.arm == "selective_rope_fox_dekker_60_4":
            q_64, k_64, v_64, clock, _, _, _ = self._compute_selective_rope_fox_qkv(x, qkv_184)
            return q_64, k_64, v_64, clock, False, None, None
        if self.arm in self.EMA_DEKKER_60_4_ARMS:
            g, _, _ = self.ema_gate(x)
            clock = torch.cumsum(g, dim=-1)
            lambdas = self.get_dekker_lambdas()
            rotary_on = True
        elif self.arm in (
            "unary_spiral_dekker_60_4",
            "unary_multibias_dekker_60_4",
            "unary_multibias_dekker_qk_60_4",
            "unary_multibias_dekker_qk_sink_60_4",
            "unary_rolesplit_qk_p2floor_60_4",
            "unary_rolesplit_qk_p2floor_2v_60_4",
        ):
            raw_g = torch.sigmoid(self.unary_gate(x).float()).transpose(1, 2)
            u_eps = self.get_unary_epsilons()
            g = (u_eps.view(1, self.n_heads, 1) + (1.0 - u_eps.view(1, self.n_heads, 1)) * raw_g) if u_eps is not None else raw_g
            clock = torch.cumsum(g, dim=-1)
            lambdas = self.get_dekker_lambdas()
            rotary_on = True
        elif self.arm in ("static_hetero_dekker_60_4", "static_hetero_dekker_qk_60_4"):
            pos_1 = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, 1, T)
            clock = (pos_1 * self.static_rates.view(1, self.n_heads, 1)).expand(B, self.n_heads, T).contiguous()
            lambdas = self.get_dekker_lambdas()
            rotary_on = True
        else:
            raw_logit = self.fox_gate(x).float().transpose(1, 2)
            neg_log_f = F.softplus(-raw_logit)
            clock = torch.cumsum(neg_log_f, dim=-1)
            lambdas = self.ones_lambda
            rotary_on = False
            v_rot_on = False

        if rotary_on and not v_rot_on:
            q_64, k_64, v_64 = _fused_qkv_dekker_60_4_qk_fwd_op(qkv_184, clock, lambdas, self.inv_freq)
        else:
            q_64, k_64, v_64 = _fused_qkv_dekker_60_4_fwd_op(qkv_184, clock, lambdas, self.inv_freq, rotary_on)
        q_64 = self._apply_vault_query_mscale(q_64, 0)
        sink_kv = self._build_virtual_sink_kv(B, T, x.device, q_64.dtype) if self.arm in self.SINK_CONSULT_DEKKER_60_4_ARMS else None
        rho = torch.sigmoid(self.consult_gate(x).float()).transpose(1, 2) if self.arm in self.SINK_CONSULT_DEKKER_60_4_ARMS else None
        return q_64, k_64, v_64, clock, v_rot_on, sink_kv, rho

    def _scaled_standard_inv_freq(self, seq_len: int) -> Tuple[torch.Tensor, float]:
        """Compute effective `inv_freq` and Q/K temperature multiplier for Dynamic-NTK or YaRN."""
        if self.rope_scaling_mode == "none" or seq_len <= self.rope_orig_max_len:
            return self.inv_freq, 1.0
        scale = float(seq_len) / float(self.rope_orig_max_len)
        if self.rope_scaling_mode == "dynamic_ntk":
            ntk_base = self.rope_base * (scale ** (self.d_head / max(2, self.d_head - 2)))
            eff_freq = 1.0 / (
                ntk_base ** (torch.arange(0, self.d_head, 2, device=self.inv_freq.device, dtype=torch.float32) / self.d_head)
            )
            return eff_freq, 1.0
        if self.rope_scaling_mode == "yarn":
            # Peng et al. (ICLR 2024): NTK-by-parts ramp (beta_fast=32, beta_slow=1) + mscale=0.1*ln(s)+1
            wavelengths = 2.0 * math.pi / self.inv_freq
            rotations = float(self.rope_orig_max_len) / wavelengths
            beta_fast, beta_slow = 32.0, 1.0
            ramp = ((rotations - beta_slow) / (beta_fast - beta_slow)).clamp(0.0, 1.0)
            eff_freq = (1.0 - ramp) * (self.inv_freq / scale) + ramp * self.inv_freq
            mscale = 0.1 * math.log(scale) + 1.0
            return eff_freq, mscale
        raise ValueError(f"Unknown rope_scaling_mode: {self.rope_scaling_mode!r}")

    def _dynamic_standard_angles_and_mscale(self, start_pos: int, T: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """True per-position Dynamic-NTK or Dynamic-YaRN angles (1, 1, T, D/2) & mscale (1, 1, T, 1)."""
        pos = torch.arange(start_pos, start_pos + T, device=device, dtype=torch.float32)  # (T,)
        scales = ((pos + 1.0) / float(self.rope_orig_max_len)).clamp(min=1.0)  # (T,)
        p_idx = torch.arange(0, self.d_head, 2, device=device, dtype=torch.float32) / float(self.d_head)  # (D/2,)
        if self.rope_scaling_mode == "true_dynamic_ntk":
            ntk_bases = self.rope_base * (scales ** (self.d_head / max(2, self.d_head - 2)))
            eff_freqs = 1.0 / (ntk_bases.unsqueeze(-1) ** p_idx.unsqueeze(0))  # (T, D/2)
            angles = (pos.unsqueeze(-1) * eff_freqs).view(1, 1, T, -1)
            mscale = torch.ones((1, 1, T, 1), device=device, dtype=torch.float32)
            return angles, mscale
        # true_dynamic_yarn: s(m) = max(1, (m+1)/L_orig), zero Q1 distortion!
        wavelengths = 2.0 * math.pi / self.inv_freq
        rotations = float(self.rope_orig_max_len) / wavelengths  # (D/2,)
        ramp = ((rotations - 1.0) / (32.0 - 1.0)).clamp(0.0, 1.0).unsqueeze(0)  # (1, D/2)
        base_f = self.inv_freq.unsqueeze(0)  # (1, D/2)
        eff_freqs = (1.0 - ramp) * (base_f / scales.unsqueeze(-1)) + ramp * base_f  # (T, D/2)
        angles = (pos.unsqueeze(-1) * eff_freqs).view(1, 1, T, -1)
        mscale = torch.where(scales > 1.0, 0.1 * torch.log(scales) + 1.0, torch.ones_like(scales)).view(1, 1, T, 1)
        return angles, mscale

    def _apply_vault_query_mscale(self, q_64: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Causal inference-time logit-temperature scaling on vault rotary Q channels `0:60` (leaves Dekker `60:64` untouched)."""
        if not self.vault_mscale or self.n_vault_heads <= 0:
            return q_64
        T = q_64.shape[2]
        if start_pos + T <= self.vault_orig_max_len:
            return q_64
        pos = torch.arange(start_pos, start_pos + T, device=q_64.device, dtype=torch.float32).view(1, 1, T, 1)
        scales = ((pos + 1.0) / float(self.vault_orig_max_len)).clamp(min=1.0)
        q_temp = (1.0 + float(self.vault_mscale_coeff) * torch.log(scales)).pow(2)
        q_scaled = q_64.clone()
        q_scaled[:, : self.n_vault_heads, :, : self.d_head - 4] = (
            q_scaled[:, : self.n_vault_heads, :, : self.d_head - 4].float() * q_temp
        ).to(q_64.dtype)
        return q_scaled

    def _apply_nope_query_mscale(self, q: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Optional Llama-4-style inference-time query temperature scaling on NoPE layers (`disabled` by default)."""
        if not self.nope_mscale:
            return q
        T = q.shape[2]
        if start_pos + T <= self.nope_orig_max_len:
            return q
        pos = torch.arange(start_pos, start_pos + T, device=q.device, dtype=torch.float32).view(1, 1, T, 1)
        # Llama-4 iRoPE causal scale: 1 + beta * ln(floor(pos / orig_max_len) + 1)
        q_temp = 1.0 + float(self.nope_mscale_beta) * torch.log(torch.floor(pos / float(self.nope_orig_max_len)) + 1.0)
        return (q.float() * q_temp).to(q.dtype)

    def _build_virtual_sink_kv(
        self,
        batch_size: int,
        t_eff: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct zero-value 14-bit Dekker virtual sink `(k_sink, v_sink)` inside unmodified FA3.

        Because `q_64[..., d-3] == q_64[..., d-1] == s_bf16` (constant across tokens and clocks) while
        `q_64[..., :d-4]` are rotary channels and `q_64[..., d-4], q_64[..., d-2]` hold `-z_m`, placing
        `(u_hi, u_lo)` with `u = (sqrt(d_head) / s_bf16) * b_h` in `k_sink[..., d-3]` and `k_sink[..., d-1]`
        (and zeros everywhere else) yields exact dot product `<q_m, k_sink> / sqrt(d_head) == b_h` with
        zero rotary oscillation, zero clock decay, and exact 1.0x autograd gradient wrt `sink_logit`.
        """
        u_scale = self._sink_u_scale
        b_eff = self.sink_logit.float()
        if self.sink_log_scale and self.n_vault_heads > 0 and t_eff > self.sink_orig_max_len:
            bonus = float(self.sink_log_coeff) * math.log(float(t_eff) / float(self.sink_orig_max_len))
            v_mask = torch.zeros_like(b_eff)
            v_mask[: self.n_vault_heads] = bonus
            b_eff = b_eff + v_mask
        u = b_eff * u_scale
        u_hi = u.detach().to(dtype)
        u_lo = (u - u_hi.float()).to(dtype)
        k_sink = torch.zeros((batch_size, self.n_heads, 1, self.d_head), device=device, dtype=dtype)
        k_sink[:, :, 0, self.d_head - 3] = u_hi.view(1, self.n_heads)
        k_sink[:, :, 0, self.d_head - 1] = u_lo.view(1, self.n_heads)
        v_sink = torch.zeros((batch_size, self.n_heads, 1, self.d_head), device=device, dtype=dtype)
        return k_sink, v_sink

    def forward_with_kv_cache(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
        ema_state: Optional[torch.Tensor] = None,
        cum_clock: Optional[torch.Tensor] = None,
        sel_state: Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Prefill (`T > 1`) or incremental single-token decode (`T == 1`) with immutable KV cache."""
        B, T, D = x.shape
        end_pos = start_pos + T

        if self.arm in self.DEKKER_60_4_ARMS:
            assert cum_clock is not None
            qkv_184 = self.qkv(x).view(B, T, self.n_heads, 3 * self.d_head - 8)
            v_rot_on = self.arm not in self.QK_ONLY_DEKKER_60_4_ARMS
            if self.arm == "selective_rope_fox_dekker_60_4":
                new_ema = ema_state
                c_in, p_in = sel_state if sel_state is not None else (None, None)
                q_64, k_64, v_64, clock_step, _, new_c, new_p = self._compute_selective_rope_fox_qkv(
                    x,
                    qkv_184,
                    cum_clock=cum_clock,
                    conv_state=None if (start_pos == 0 and c_in is None) else c_in,
                    phi_offset=p_in,
                    return_cache=True,
                )
                new_clock = clock_step[:, :, -1]
                self._last_sel_state = (new_c, new_p)
            else:
                if self.arm in self.EMA_DEKKER_60_4_ARMS:
                    assert ema_state is not None
                    g, _, new_ema = self.ema_gate(x, prev_state=None if (start_pos == 0 and T > 1) else ema_state)
                    lambdas = self.get_dekker_lambdas()
                    rotary_on = True
                    clock_step = cum_clock.unsqueeze(-1) + torch.cumsum(g, dim=-1)
                elif self.arm in (
                    "unary_spiral_dekker_60_4",
                    "unary_multibias_dekker_60_4",
                    "unary_multibias_dekker_qk_60_4",
                    "unary_multibias_dekker_qk_sink_60_4",
                    "unary_rolesplit_qk_p2floor_60_4",
                    "unary_rolesplit_qk_p2floor_2v_60_4",
                ):
                    new_ema = ema_state
                    raw_g = torch.sigmoid(self.unary_gate(x).float()).transpose(1, 2)
                    u_eps = self.get_unary_epsilons()
                    g = (u_eps.view(1, self.n_heads, 1) + (1.0 - u_eps.view(1, self.n_heads, 1)) * raw_g) if u_eps is not None else raw_g
                    lambdas = self.get_dekker_lambdas()
                    rotary_on = True
                    clock_step = cum_clock.unsqueeze(-1) + torch.cumsum(g, dim=-1)
                elif self.arm in ("static_hetero_dekker_60_4", "static_hetero_dekker_qk_60_4"):
                    new_ema = ema_state
                    pos_1 = torch.arange(start_pos + 1, end_pos + 1, device=x.device, dtype=torch.float32).view(1, 1, T)
                    clock_step = (pos_1 * self.static_rates.view(1, self.n_heads, 1)).expand(B, self.n_heads, T).contiguous()
                    lambdas = self.get_dekker_lambdas()
                    rotary_on = True
                else:
                    new_ema = ema_state
                    # Authentic FoX per-step non-negative log decay: -log(sigmoid(z)) = softplus(-z)
                    g = F.softplus(-self.fox_gate(x).float()).transpose(1, 2)
                    lambdas = self.ones_lambda
                    rotary_on = False
                    v_rot_on = False
                    clock_step = cum_clock.unsqueeze(-1) + torch.cumsum(g, dim=-1)

                new_clock = clock_step[:, :, -1]
                if rotary_on and not v_rot_on:
                    q_64, k_64, v_64 = _fused_qkv_dekker_60_4_qk_fwd_op(qkv_184, clock_step, lambdas, self.inv_freq)
                else:
                    q_64, k_64, v_64 = _fused_qkv_dekker_60_4_fwd_op(qkv_184, clock_step, lambdas, self.inv_freq, rotary_on)
                q_64 = self._apply_vault_query_mscale(q_64, start_pos)
            if self.arm in self.SINK_CONSULT_DEKKER_60_4_ARMS:
                if start_pos == 0 or self.sink_log_scale:
                    k_sink, v_sink = self._build_virtual_sink_kv(B, end_pos, x.device, q_64.dtype)
                    k_cache[:, :, :1, :] = k_sink
                    v_cache[:, :, :1, :] = v_sink
                k_cache[:, :, start_pos + 1 : end_pos + 1, :] = k_64
                v_cache[:, :, start_pos + 1 : end_pos + 1, :] = v_64
                if start_pos == 0 and T > 1:
                    q_ext = torch.cat([torch.zeros((B, self.n_heads, 1, self.d_head), device=x.device, dtype=q_64.dtype), q_64], dim=2)
                    attn_out = F.scaled_dot_product_attention(
                        q_ext, k_cache[:, :, : end_pos + 1, :], v_cache[:, :, : end_pos + 1, :], is_causal=True
                    )[:, :, 1:, :]
                elif T == 1:
                    attn_out = F.scaled_dot_product_attention(
                        q_64, k_cache[:, :, : end_pos + 1, :], v_cache[:, :, : end_pos + 1, :], is_causal=False
                    )
                else:
                    q_idx = torch.arange(start_pos + 1, end_pos + 1, device=x.device).view(T, 1)
                    k_idx = torch.arange(0, end_pos + 1, device=x.device).view(1, end_pos + 1)
                    attn_out = F.scaled_dot_product_attention(
                        q_64,
                        k_cache[:, :, : end_pos + 1, :],
                        v_cache[:, :, : end_pos + 1, :],
                        attn_mask=(k_idx <= q_idx),
                        is_causal=False,
                    )
                rho = torch.sigmoid(self.consult_gate(x).float()).transpose(1, 2).to(attn_out.dtype)
                attn_out = attn_out * rho.unsqueeze(-1)
            else:
                k_cache[:, :, start_pos:end_pos, :] = k_64
                v_cache[:, :, start_pos:end_pos, :] = v_64

                if start_pos == 0 and T > 1:
                    attn_out = F.scaled_dot_product_attention(
                        q_64, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=True
                    )
                elif T == 1:
                    attn_out = F.scaled_dot_product_attention(
                        q_64, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=False
                    )
                else:
                    q_idx = torch.arange(start_pos, end_pos, device=x.device).view(T, 1)
                    k_idx = torch.arange(0, end_pos, device=x.device).view(1, end_pos)
                    attn_out = F.scaled_dot_product_attention(
                        q_64, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], attn_mask=(k_idx <= q_idx), is_causal=False
                    )
            if v_rot_on:
                out_btd = _fused_out_rotary_btd_fwd_op(attn_out, clock_step, self.inv_freq)
            else:
                out_btd = attn_out.transpose(1, 2).contiguous().view(B, T, D)
            return self.o_proj(out_btd), new_ema, new_clock

        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)

        if self.arm in ("v2_spiral_62_2", "fixed_spiral_62_2"):
            if self.arm == "v2_spiral_62_2":
                assert ema_state is not None and cum_clock is not None
                if start_pos == 0 and T > 1:
                    g, _, new_ema = self.ema_gate(x, prev_state=None)
                else:
                    g, _, new_ema = self.ema_gate(x, prev_state=ema_state)
                clock_step = cum_clock.unsqueeze(-1) + torch.cumsum(g, dim=-1)  # (B, H, T) fp32
                new_clock = clock_step[:, :, -1]
            else:
                new_ema = ema_state
                clock_step = (
                    torch.arange(start_pos + 1, end_pos + 1, device=x.device, dtype=torch.float32)
                    .view(1, 1, T)
                    .expand(B, self.n_heads, T)
                    .contiguous()
                )
                new_clock = clock_step[:, :, -1]

            lambdas = F.softplus(self.spiral_eta.float())
            q_64, k_64, v_rot = _fused_qkv_62_2_fwd_op(qkv, clock_step, lambdas, self.inv_freq)
            k_cache[:, :, start_pos:end_pos, :] = k_64
            v_cache[:, :, start_pos:end_pos, :] = v_rot

            if start_pos == 0 and T > 1:
                attn_out = F.scaled_dot_product_attention(
                    q_64, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=True
                )
            elif T == 1:
                attn_out = F.scaled_dot_product_attention(
                    q_64, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=False
                )
            else:
                q_idx = torch.arange(start_pos, end_pos, device=x.device).view(T, 1)
                k_idx = torch.arange(0, end_pos, device=x.device).view(1, end_pos)
                mask = k_idx <= q_idx
                attn_out = F.scaled_dot_product_attention(
                    q_64, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], attn_mask=mask, is_causal=False
                )
            out_btd = _fused_out_rotary_btd_fwd_op(attn_out, clock_step, self.inv_freq)
            return self.o_proj(out_btd), new_ema, new_clock

        if self.arm == "standard_rope":
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            if self.rope_scaling_mode in ("true_dynamic_ntk", "true_dynamic_yarn"):
                angles, mscale_t = self._dynamic_standard_angles_and_mscale(start_pos, T, x.device)
                cos, sin = torch.cos(angles), torch.sin(angles)
                ms = mscale_t.to(q.dtype)
                q_rot = apply_rotary_pre_cast(q, cos.to(q.dtype), sin.to(q.dtype)) * ms
                k_rot = apply_rotary_pre_cast(k, cos.to(k.dtype), sin.to(k.dtype)) * ms
            else:
                eff_freq, mscale = self._scaled_standard_inv_freq(max(end_pos, k_cache.shape[2]))
                if HAS_TRITON and x.is_cuda:
                    pos_clock = (
                        torch.arange(start_pos, end_pos, device=x.device, dtype=torch.float32)
                        .view(1, 1, T)
                        .expand(B, self.n_heads, T)
                        .contiguous()
                    )
                    q_rot = _clock_rotary_fwd_op(q, pos_clock, eff_freq, 1.0, float(mscale))
                    k_rot = _clock_rotary_fwd_op(k, pos_clock, eff_freq, 1.0, float(mscale))
                else:
                    pos = torch.arange(start_pos, end_pos, device=x.device, dtype=torch.float32).view(1, 1, T, 1)
                    angles = pos * eff_freq.view(1, 1, 1, -1)
                    cos, sin = torch.cos(angles), torch.sin(angles)
                    q_rot = apply_rotary_pre_cast(q, cos.to(q.dtype), sin.to(q.dtype), scale=mscale)
                    k_rot = apply_rotary_pre_cast(k, cos.to(k.dtype), sin.to(k.dtype), scale=mscale)
            k_cache[:, :, start_pos:end_pos, :] = k_rot
            v_cache[:, :, start_pos:end_pos, :] = v
            if start_pos == 0 and T > 1:
                attn_out = F.scaled_dot_product_attention(
                    q_rot, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=True
                )
            elif T == 1:
                attn_out = F.scaled_dot_product_attention(
                    q_rot, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=False
                )
            else:
                q_idx = torch.arange(start_pos, end_pos, device=x.device).view(T, 1)
                k_idx = torch.arange(0, end_pos, device=x.device).view(1, end_pos)
                attn_out = F.scaled_dot_product_attention(
                    q_rot, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], attn_mask=(k_idx <= q_idx), is_causal=False
                )
            out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))
            return out, ema_state, cum_clock

        if self.arm == "standard_nope":
            q = self._apply_nope_query_mscale(qkv[:, :, 0].transpose(1, 2), start_pos)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            k_cache[:, :, start_pos:end_pos, :] = k
            v_cache[:, :, start_pos:end_pos, :] = v
            if start_pos == 0 and T > 1:
                attn_out = F.scaled_dot_product_attention(
                    q, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=True
                )
            elif T == 1:
                attn_out = F.scaled_dot_product_attention(
                    q, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=False
                )
            else:
                q_idx = torch.arange(start_pos, end_pos, device=x.device).view(T, 1)
                k_idx = torch.arange(0, end_pos, device=x.device).view(1, end_pos)
                attn_out = F.scaled_dot_product_attention(
                    q, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], attn_mask=(k_idx <= q_idx), is_causal=False
                )
            out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))
            return out, ema_state, cum_clock

        raise NotImplementedError(f"KV-cache decode not implemented for arm={self.arm}")

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        diag: Optional[Dict[str, torch.Tensor]] = {} if return_diagnostics else None

        if self.arm in self.DEKKER_60_4_ARMS:
            qkv_184 = self.qkv(x).view(B, T, self.n_heads, 3 * self.d_head - 8)
            v_rot_on = self.arm not in self.QK_ONLY_DEKKER_60_4_ARMS
            if self.arm == "selective_rope_fox_dekker_60_4":
                q_64, k_64, v_64, clock, diag_g, _, _ = self._compute_selective_rope_fox_qkv(x, qkv_184)
            else:
                if self.arm in self.EMA_DEKKER_60_4_ARMS:
                    g, _, _ = self.ema_gate(x)  # fp32
                    clock = torch.cumsum(g, dim=-1)
                    lambdas = self.get_dekker_lambdas()
                    rotary_on = True
                    diag_g = g
                elif self.arm in (
                    "unary_spiral_dekker_60_4",
                    "unary_multibias_dekker_60_4",
                    "unary_multibias_dekker_qk_60_4",
                    "unary_multibias_dekker_qk_sink_60_4",
                    "unary_rolesplit_qk_p2floor_60_4",
                    "unary_rolesplit_qk_p2floor_2v_60_4",
                ):
                    raw_g = torch.sigmoid(self.unary_gate(x).float()).transpose(1, 2)
                    u_eps = self.get_unary_epsilons()
                    g = (u_eps.view(1, self.n_heads, 1) + (1.0 - u_eps.view(1, self.n_heads, 1)) * raw_g) if u_eps is not None else raw_g
                    clock = torch.cumsum(g, dim=-1)
                    lambdas = self.get_dekker_lambdas()
                    rotary_on = True
                    diag_g = g
                elif self.arm in ("static_hetero_dekker_60_4", "static_hetero_dekker_qk_60_4"):
                    pos_1 = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, 1, T)
                    clock = (pos_1 * self.static_rates.view(1, self.n_heads, 1)).expand(B, self.n_heads, T).contiguous()
                    lambdas = self.get_dekker_lambdas()
                    rotary_on = True
                    diag_g = self.static_rates.view(1, self.n_heads, 1).expand(B, self.n_heads, T)
                else:
                    raw_logit = self.fox_gate(x).float().transpose(1, 2)
                    neg_log_f = F.softplus(-raw_logit)  # -log(f_t) >= 0
                    clock = torch.cumsum(neg_log_f, dim=-1)
                    lambdas = self.ones_lambda
                    rotary_on = False
                    v_rot_on = False
                    diag_g = 1.0 - torch.sigmoid(raw_logit)  # forget rate 1 - f_t in (0, 1)

                if rotary_on and not v_rot_on:
                    q_64, k_64, v_64 = _fused_qkv_dekker_60_4_qk_fwd_op(qkv_184, clock, lambdas, self.inv_freq)
                else:
                    q_64, k_64, v_64 = _fused_qkv_dekker_60_4_fwd_op(qkv_184, clock, lambdas, self.inv_freq, rotary_on)
                q_64 = self._apply_vault_query_mscale(q_64, 0)
            if self.arm in self.SINK_CONSULT_DEKKER_60_4_ARMS:
                k_sink, v_sink = self._build_virtual_sink_kv(B, T, x.device, q_64.dtype)
                q_ext = torch.cat([torch.zeros((B, self.n_heads, 1, self.d_head), device=x.device, dtype=q_64.dtype), q_64], dim=2)
                k_ext = torch.cat([k_sink, k_64], dim=2)
                v_ext = torch.cat([v_sink, v_64], dim=2)
                attn_out = F.scaled_dot_product_attention(q_ext, k_ext, v_ext, is_causal=True)[:, :, 1:, :]
                rho = torch.sigmoid(self.consult_gate(x).float()).transpose(1, 2)
                attn_out = attn_out * rho.to(attn_out.dtype).unsqueeze(-1)
                if diag is not None:
                    diag["consult_gate"] = rho.detach()
                    diag["sink_logit"] = self.sink_logit.detach().float()
            else:
                attn_out = F.scaled_dot_product_attention(q_64, k_64, v_64, is_causal=True)
            if v_rot_on:
                out_btd = _fused_out_rotary_btd_fwd_op(attn_out, clock, self.inv_freq)
            else:
                out_btd = attn_out.transpose(1, 2).contiguous().view(B, T, D)
            if diag is not None:
                diag["g"] = diag_g.detach()
                diag["clock"] = clock.detach()
            return self.o_proj(out_btd), diag

        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)

        if self.arm in ("v2_spiral_62_2", "fixed_spiral_62_2"):
            if self.arm == "v2_spiral_62_2":
                g, _, _ = self.ema_gate(x)  # fp32
                clock = torch.cumsum(g, dim=-1)  # fp32
            else:
                g = None
                clock = (
                    torch.arange(1, T + 1, device=x.device, dtype=torch.float32)
                    .view(1, 1, T)
                    .expand(B, self.n_heads, T)
                    .contiguous()
                )
            lambdas = F.softplus(self.spiral_eta.float())
            q_64, k_64, v_rot = _fused_qkv_62_2_fwd_op(qkv, clock, lambdas, self.inv_freq)
            attn_out = F.scaled_dot_product_attention(q_64, k_64, v_rot, is_causal=True)
            out_btd = _fused_out_rotary_btd_fwd_op(attn_out, clock, self.inv_freq)
            if diag is not None:
                if g is not None:
                    diag["g"] = g.detach()
                diag["clock"] = clock.detach()
            return self.o_proj(out_btd), diag

        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        if self.arm == "standard_rope":
            if self.rope_scaling_mode in ("true_dynamic_ntk", "true_dynamic_yarn"):
                angles, mscale_t = self._dynamic_standard_angles_and_mscale(0, T, x.device)
                cos, sin = torch.cos(angles), torch.sin(angles)
                ms = mscale_t.to(q.dtype)
                q = apply_rotary_pre_cast(q, cos.to(q.dtype), sin.to(q.dtype)) * ms
                k = apply_rotary_pre_cast(k, cos.to(k.dtype), sin.to(k.dtype)) * ms
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                if diag is not None:
                    pos = torch.arange(T, device=x.device, dtype=torch.float32).view(1, 1, T)
                    diag["clock"] = pos.expand(B, self.n_heads, T)
            else:
                eff_freq, mscale = self._scaled_standard_inv_freq(T)
                pos = torch.arange(T, device=x.device, dtype=torch.float32).view(1, 1, T, 1)
                angles = pos * eff_freq.view(1, 1, 1, -1)
                cos, sin = torch.cos(angles), torch.sin(angles)
                q = apply_rotary_pre_cast(q, cos.to(q.dtype), sin.to(q.dtype), scale=mscale)
                k = apply_rotary_pre_cast(k, cos.to(k.dtype), sin.to(k.dtype), scale=mscale)
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                if diag is not None:
                    diag["clock"] = pos.squeeze(-1).expand(B, self.n_heads, T)

        elif self.arm == "standard_nope":
            q = self._apply_nope_query_mscale(q, 0)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if diag is not None:
                diag["clock"] = torch.zeros((B, self.n_heads, T), device=x.device, dtype=torch.float32)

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
            g, log_one_minus_g, _ = self.ema_gate(x, need_log_decay=True)
            assert log_one_minus_g is not None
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
            v_rot = fused_clock_rotary(v, clock, self.inv_freq, sign=-1.0)
            q_rot = fused_clock_rotary(q, clock, self.inv_freq, sign=1.0)
            k_rot = fused_clock_rotary(k, clock, self.inv_freq, sign=1.0)
            if self.arm == "state_gated_qkv":
                attn_out = F.scaled_dot_product_attention(q_rot, k_rot, v_rot, is_causal=True)
            elif self.arm == "v2_spiral_flex":
                lambdas = F.softplus(self.spiral_eta.float())
                attn_out = flex_spiral_sdpa_64(q_rot, k_rot, v_rot, clock, lambdas)
            else:
                lambdas = F.softplus(self.spiral_eta.float())
                attn_out = flash_spiral_sdpa_aligned(q_rot, k_rot, v_rot, clock, lambdas)
            attn_out = fused_clock_rotary(attn_out, clock, self.inv_freq, sign=1.0)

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


def resolve_layer_arm(model_arm: str, layer_idx: int, n_layers: int) -> str:
    """Resolve per-layer attention arm (supports split-depth clocking and 3:1 RoPE:NoPE interleaving)."""
    if model_arm == "irope_3to1":
        is_nope = ((layer_idx + 1) % 4 == 0) or (n_layers < 4 and layer_idx == n_layers - 1)
        return "standard_nope" if is_nope else "standard_rope"
    if model_arm == "split_ema2_unary10_dekker_60_4":
        n_shallow = min(2, max(1, n_layers - 1)) if n_layers > 1 else 1
        return "v21_floor_dekker_60_4" if layer_idx < n_shallow else "unary_spiral_dekker_60_4"
    if model_arm == "split_ema2_rolesplit_60_4":
        n_shallow = min(2, max(1, n_layers - 1)) if n_layers > 1 else 1
        return "v21_rolesplit_dekker_60_4" if layer_idx < n_shallow else "unary_multibias_dekker_60_4"
    if model_arm == "split_ema2_rolesplit_qk_60_4":
        n_shallow = min(2, max(1, n_layers - 1)) if n_layers > 1 else 1
        return "v21_rolesplit_dekker_qk_60_4" if layer_idx < n_shallow else "unary_multibias_dekker_qk_60_4"
    if model_arm == "split_ema2_rolesplit_qk_sink_60_4":
        n_shallow = min(2, max(1, n_layers - 1)) if n_layers > 1 else 1
        return "v21_rolesplit_dekker_qk_sink_60_4" if layer_idx < n_shallow else "unary_multibias_dekker_qk_sink_60_4"
    if model_arm == "split_ema2_rolesplit_qk_p2floor_60_4":
        n_shallow = min(2, max(1, n_layers - 1)) if n_layers > 1 else 1
        return "v21_rolesplit_qk_p2floor_60_4" if layer_idx < n_shallow else "unary_rolesplit_qk_p2floor_60_4"
    if model_arm == "split_ema2_rolesplit_qk_p2floor_2v_60_4":
        n_shallow = min(2, max(1, n_layers - 1)) if n_layers > 1 else 1
        return "v21_rolesplit_qk_p2floor_2v_60_4" if layer_idx < n_shallow else "unary_rolesplit_qk_p2floor_2v_60_4"
    return model_arm


def compute_matched_dff(cfg: ScaleLMConfig, arm: str) -> int:
    """Adjust MLP hidden width `d_ff` so every arm matches `standard_rope` total parameters."""
    if not cfg.param_match or arm == "standard_rope":
        return cfg.base_d_ff

    probe_std = ScaleAttentionArm(cfg.d_model, cfg.n_heads, "standard_rope", cfg.rope_base, cfg.d_gate_ema, cfg.d_gate_gram)
    std_per_layer = sum(p.numel() for p in probe_std.parameters())
    extra_total = 0
    for li in range(cfg.n_layers):
        l_arm = resolve_layer_arm(arm, li, cfg.n_layers)
        probe_l = ScaleAttentionArm(cfg.d_model, cfg.n_heads, l_arm, cfg.rope_base, cfg.d_gate_ema, cfg.d_gate_gram)
        extra_total += sum(p.numel() for p in probe_l.parameters()) - std_per_layer
    # Each d_ff unit across n_layers costs n_layers * 2 * d_model parameters in (fc1, fc2)
    delta_ff = round(extra_total / (cfg.n_layers * 2.0 * cfg.d_model))
    dff = max(64, cfg.base_d_ff - delta_ff)
    if dff % 2 == 1:
        dff -= 1  # Keep even width for packed bf16x2 cuBLAS vector alignment without exceeding baseline params
    return dff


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
                    arm=resolve_layer_arm(arm, li, cfg.n_layers),
                    rope_base=cfg.rope_base,
                    d_gate_ema=cfg.d_gate_ema,
                    d_gate_gram=cfg.d_gate_gram,
                )
                for li in range(cfg.n_layers)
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
                if hasattr(blk.attn.ema_gate, "res_gate"):
                    nn.init.normal_(blk.attn.ema_gate.res_gate.weight, mean=0.0, std=std)
                    if not blk.attn.ema_gate.res_gate.bias.is_meta:
                        with torch.no_grad():
                            init_b = (
                                torch.linspace(-3.5, 2.0, steps=self.cfg.n_heads)
                                if self.cfg.n_heads > 1
                                else torch.tensor([-0.5])
                            )
                            blk.attn.ema_gate.res_gate.bias.copy_(
                                init_b.to(
                                    device=blk.attn.ema_gate.res_gate.bias.device,
                                    dtype=blk.attn.ema_gate.res_gate.bias.dtype,
                                )
                            )
            if hasattr(blk.attn, "gram_gate"):
                nn.init.normal_(blk.attn.gram_gate.u_proj.weight, mean=0.0, std=std)
            if hasattr(blk.attn, "unary_gate"):
                nn.init.normal_(blk.attn.unary_gate.weight, mean=0.0, std=std)
                if blk.attn.arm in (
                    "unary_multibias_dekker_60_4",
                    "unary_multibias_dekker_qk_60_4",
                    "unary_multibias_dekker_qk_sink_60_4",
                    "unary_rolesplit_qk_p2floor_60_4",
                    "unary_rolesplit_qk_p2floor_2v_60_4",
                ) and not blk.attn.unary_gate.bias.is_meta:
                    with torch.no_grad():
                        H = self.cfg.n_heads
                        if H == 1:
                            ub = torch.tensor([0.0])
                        elif H == 2:
                            ub = torch.tensor([-4.5, 2.0])
                        elif H <= 4:
                            ub = torch.cat([torch.tensor([-4.5]), torch.linspace(-1.5, 0.0, steps=H - 2), torch.tensor([2.0])])
                        else:
                            n_z = blk.attn.n_vault_heads if blk.attn.n_vault_heads > 0 else max(1, H // 4)
                            vault_b = torch.linspace(-4.5, -3.5, steps=n_z)
                            disc_b = torch.linspace(-1.5, 0.25, steps=H - n_z - 2)
                            ruler_b = torch.tensor([1.2, 2.0])
                            ub = torch.cat([vault_b, disc_b, ruler_b], dim=0)
                        blk.attn.unary_gate.bias.copy_(
                            ub.to(device=blk.attn.unary_gate.bias.device, dtype=blk.attn.unary_gate.bias.dtype)
                        )
                else:
                    nn.init.zeros_(blk.attn.unary_gate.bias)
            if hasattr(blk.attn, "sel_phi_down"):
                nn.init.normal_(blk.attn.sel_phi_down.weight, mean=0.0, std=std)
                nn.init.normal_(blk.attn.sel_phi_up.weight, mean=0.0, std=std)
                nn.init.normal_(blk.attn.sel_phi_conv.weight, mean=0.0, std=std)
                nn.init.normal_(blk.attn.sel_phase_gate.weight, mean=0.0, std=std)
                if not blk.attn.sel_phase_gate.bias.is_meta:
                    nn.init.zeros_(blk.attn.sel_phase_gate.bias)
            if hasattr(blk.attn, "consult_gate"):
                nn.init.normal_(blk.attn.consult_gate.weight, mean=0.0, std=std)
                if not blk.attn.consult_gate.bias.is_meta:
                    with torch.no_grad():
                        blk.attn.consult_gate.bias.fill_(2.0)
            if hasattr(blk.attn, "sink_logit") and not blk.attn.sink_logit.is_meta:
                with torch.no_grad():
                    blk.attn.sink_logit.zero_()
            if hasattr(blk.attn, "fox_gate"):
                nn.init.normal_(blk.attn.fox_gate.weight, mean=0.0, std=std)
                if not blk.attn.fox_gate.bias.is_meta:
                    with torch.no_grad():
                        blk.attn.fox_gate.bias.copy_(
                            torch.linspace(
                                1.5,
                                6.5,
                                steps=self.cfg.n_heads,
                                device=blk.attn.fox_gate.bias.device,
                                dtype=blk.attn.fox_gate.bias.dtype,
                            )
                        )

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

    def set_rope_scaling(self, mode: str = "none", orig_max_len: int = 1024) -> None:
        """Configure zero-shot inference frequency scaling (`none`, `dynamic_ntk`, `yarn`)."""
        if int(orig_max_len) < 1:
            raise ValueError(f"orig_max_len must be >= 1, got {orig_max_len}")
        for blk in self.blocks:
            blk.attn.rope_scaling_mode = mode
            blk.attn.rope_orig_max_len = orig_max_len

    def set_vault_mscale(self, enabled: bool = True, orig_max_len: int = 1024, coeff: float = 0.1) -> None:
        """Toggle causal inference-time logit-temperature scaling on role-split vault heads (`0:60` rotary Q)."""
        if int(orig_max_len) < 1:
            raise ValueError(f"orig_max_len must be >= 1, got {orig_max_len}")
        for blk in self.blocks:
            blk.attn.vault_mscale = bool(enabled)
            blk.attn.vault_orig_max_len = int(orig_max_len)
            blk.attn.vault_mscale_coeff = float(coeff)

    def set_sink_log_scale(self, enabled: bool = True, orig_max_len: int = 1024, coeff: float = 1.0) -> None:
        """Toggle optional inference-time `+coeff*ln(max(1, T/orig_max_len))` vault sink scaling on sink arms."""
        if int(orig_max_len) < 1:
            raise ValueError(f"orig_max_len must be >= 1, got {orig_max_len}")
        for blk in self.blocks:
            blk.attn.sink_log_scale = bool(enabled)
            blk.attn.sink_orig_max_len = int(orig_max_len)
            blk.attn.sink_log_coeff = float(coeff)

    def set_nope_mscale(self, enabled: bool = True, orig_max_len: int = 1024, beta: float = 0.1) -> None:
        """Toggle optional Llama-4-style causal query temperature scaling on `standard_nope` layers."""
        if int(orig_max_len) < 1:
            raise ValueError(f"orig_max_len must be >= 1, got {orig_max_len}")
        for blk in self.blocks:
            blk.attn.nope_mscale = bool(enabled)
            blk.attn.nope_orig_max_len = int(orig_max_len)
            blk.attn.nope_mscale_beta = float(beta)

    def set_static_clock_rates(self, rates_per_layer: Sequence[Sequence[float]]) -> None:
        """Load fixed per-(layer, head) clock speeds into `static_hetero_dekker_60_4` buffers."""
        if len(rates_per_layer) != len(self.blocks):
            raise ValueError(f"Expected {len(self.blocks)} layers of rates, got {len(rates_per_layer)}")
        for li, (blk, rates) in enumerate(zip(self.blocks, rates_per_layer)):
            if not hasattr(blk.attn, "static_rates"):
                raise ValueError(f"Layer {li} arm {blk.attn.arm!r} has no static_rates buffer")
            t_r = torch.as_tensor(rates, device=blk.attn.static_rates.device, dtype=torch.float32)
            if t_r.shape != (blk.attn.n_heads,):
                raise ValueError(f"Layer {li} rate shape {tuple(t_r.shape)} != ({blk.attn.n_heads},)")
            blk.attn.static_rates.copy_(t_r)

    def init_kv_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, Any]:
        """Allocate immutable paged/contiguous KV cache + O(1) (`33`-float/head) EMA prefix state."""
        L = self.cfg.n_layers
        H = self.cfg.n_heads
        Dh = self.cfg.d_model // H
        Dg = self.cfg.d_gate_ema
        k_caches = [
            torch.zeros(
                (
                    batch_size,
                    H,
                    max_seq_len + (1 if self.blocks[li].attn.arm in ScaleAttentionArm.SINK_CONSULT_DEKKER_60_4_ARMS else 0),
                    Dh,
                ),
                device=device,
                dtype=dtype,
            )
            for li in range(L)
        ]
        v_caches = [
            torch.zeros(
                (
                    batch_size,
                    H,
                    max_seq_len + (1 if self.blocks[li].attn.arm in ScaleAttentionArm.SINK_CONSULT_DEKKER_60_4_ARMS else 0),
                    Dh,
                ),
                device=device,
                dtype=dtype,
            )
            for li in range(L)
        ]
        ema_states = [
            torch.zeros((batch_size, H, Dg), device=device, dtype=torch.float32)
            if self.blocks[li].attn.arm in ("v2_spiral_62_2", *ScaleAttentionArm.EMA_DEKKER_60_4_ARMS)
            else None
            for li in range(L)
        ]
        cum_clocks = [
            torch.zeros((batch_size, H), device=device, dtype=torch.float32)
            if self.blocks[li].attn.arm in ("v2_spiral_62_2", *ScaleAttentionArm.DEKKER_60_4_ARMS)
            else None
            for li in range(L)
        ]
        cache_out: Dict[str, Any] = {
            "k": k_caches,
            "v": v_caches,
            "ema": ema_states,
            "clock": cum_clocks,
            "pos": 0,
        }
        if any(self.blocks[li].attn.arm == "selective_rope_fox_dekker_60_4" for li in range(L)):
            P = (Dh - 4) // 2
            cache_out["sel_conv"] = [
                torch.zeros((batch_size, H * P, 3), device=device, dtype=dtype)
                if self.blocks[li].attn.arm == "selective_rope_fox_dekker_60_4"
                else None
                for li in range(L)
            ]
            cache_out["sel_phi"] = [
                torch.zeros((batch_size, H, P), device=device, dtype=torch.float32)
                if self.blocks[li].attn.arm == "selective_rope_fox_dekker_60_4"
                else None
                for li in range(L)
            ]
        return cache_out

    def forward_with_kv_cache(
        self,
        idx: torch.Tensor,
        cache: Dict[str, Any],
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        """Run prefill or `T = 1` autoregressive step updating `cache` in-place."""
        start_pos = int(cache["pos"])
        x = self.tok_emb(idx)
        has_sel = "sel_conv" in cache
        for li, blk in enumerate(self.blocks):
            sel_st = (cache["sel_conv"][li], cache["sel_phi"][li]) if has_sel else None
            a_out, new_ema, new_clock = blk.attn.forward_with_kv_cache(
                blk.norm1(x),
                k_cache=cache["k"][li],
                v_cache=cache["v"][li],
                start_pos=start_pos,
                ema_state=cache["ema"][li],
                cum_clock=cache["clock"][li],
                sel_state=sel_st,
            )
            cache["ema"][li] = new_ema
            cache["clock"][li] = new_clock
            if has_sel and blk.attn.arm == "selective_rope_fox_dekker_60_4":
                new_c, new_p = blk.attn._last_sel_state
                cache["sel_conv"][li] = new_c
                cache["sel_phi"][li] = new_p
            x = x + a_out
            x = x + blk.fc2(F.gelu(blk.fc1(blk.norm2(x)), approximate="tanh"))
        cache["pos"] = start_pos + idx.shape[1]
        x = self.final_norm(x)
        return self.lm_head(x) if return_all_logits else self.lm_head(x[:, -1:, :])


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

        metronome_collapsed = layer_mean > 0.92 or within_seq_std < 0.04
        nope_collapsed = layer_mean < 0.05 or within_seq_std < 0.04
        healthy = (0.05 <= layer_mean <= 0.92) and (within_seq_std >= 0.04)
        if healthy:
            non_degenerate_count += 1

        n_near_nope_heads = sum(1 for hm in head_means if hm < 0.05)
        entry: Dict[str, Any] = {
            "layer": li,
            "mean_g": round(layer_mean, 4),
            "within_seq_std_g": round(within_seq_std, 4),
            "head_mean_g": head_means,
            "n_near_nope_heads": n_near_nope_heads,
            "status": "healthy_odometer" if healthy else ("nope_collapse" if layer_mean < 0.05 else ("metronome_collapse" if layer_mean > 0.92 else "low_variance_collapse")),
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
