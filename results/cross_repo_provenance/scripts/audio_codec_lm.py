"""Phase 1 — 1D Audio Codec LM (`124M` GQA, `d_head = 128`) with 5 Strictly Matched Arms.

Implements the five pre-registered architectures from `PREREG_AUDIO_CODEC_124M.md` on a
Llama-3-style 12-layer SwiGLU GQA backbone (`d_model=1024, H_q=8, H_kv=4, d_head=128`,
`~124.8M` params, 16-aligned per-layer `d_ff` matching `< 0.05%` spread):

1. `standard_rope`: Standard GQA RoPE (`rope_base = 10,000.0`, matched fused Triton RoPE).
2. `cd_rope_causal`: Causal Convolutional Dynamic RoPE (left-padded depthwise `Conv1d(k=7)` +
   `SiLU` + pointwise projection predicting per-KV-group shift `Δt`, `p_{t,k} = t + Δt_{t,k}`),
   pre-empting Dec 2026 `arXiv:2612.00675`.
3. `fox_dekker_scalar`: 14-bit Dekker Forgetting Transformer (`clock_mode="fox"`, scalar forget
   gate, no rotary phase, unmodified `124+4` FlashAttention).
4. `helical_gqa_v21`: Paper 1 v2.1 GQA Helical State-Gated RoPE (`124+4` Dekker double-`bf16`,
   two-level chunked causal EMA cosine novelty, role-split hard-zero `eps_0 == 0` vault group +
   `init_eps = 0.85` syntactic ruler, full temporal Value rotation, `tau = 0`).
5. `helical_gqa_v21_deadzone`: `helical_gqa_v21` + learnable per-KV-group dead-zone
   `tau_k = softplus(deadzone_beta_k)` (`init_deadzone = 0.06`, `48` total extra scalars).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.optimizer import register_optimizer_step_post_hook

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

try:
    F.scaled_dot_product_attention(
        torch.zeros(1, 2, 1, 4),
        torch.zeros(1, 1, 1, 4),
        torch.zeros(1, 1, 1, 4),
        enable_gqa=True,
    )
    HAS_SDPA_GQA = True
except TypeError:
    HAS_SDPA_GQA = False

VALID_AUDIO_ARMS = (
    "standard_rope",
    "cd_rope_causal",
    "fox_dekker_scalar",
    "helical_gqa_v21",
    "helical_gqa_v21_deadzone",
    "split_ema2_linear_audio",
    "decoupled_ema_rot_linear_forget",
    "split_ema2_nope_vault_audio",
)

S_BF16_ANCHOR = 4.0
Z_SCALE_128 = math.sqrt(128.0) / S_BF16_ANCHOR  # 2 * sqrt(2)
Q_SCALE_124_TO_128 = math.sqrt(128.0 / 124.0)


def _gqa_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
    if HAS_SDPA_GQA:
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
    g = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(
        q, k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1), is_causal=is_causal
    )


# ---------------------------------------------------------------------------
# 1. Two-Level TensorCore Block-Chunked Causal EMA Scan (O(T) Memory)
# ---------------------------------------------------------------------------

_EMA_GRID_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_ema_grids(chunk_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (chunk_size, str(device))
    if key not in _EMA_GRID_CACHE:
        idx = torch.arange(chunk_size, device=device, dtype=torch.float32)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        end_off = (chunk_size - 1.0) - idx
        _EMA_GRID_CACHE[key] = (idx, diff, end_off)
    return _EMA_GRID_CACHE[key]


def chunked_audio_ema_prev_scan(
    u: torch.Tensor,
    gammas: torch.Tensor,
    chunk_size: int = 128,
    use_bf16_tc: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strict causal EMA `S_{t-1}` for `u: (B, H_kv, T, D_g)` in O(T) memory."""
    B, Hk, T, Dg = u.shape
    device = u.device
    g_f = gammas.float()

    if T == 1:
        s_prev = torch.zeros_like(u, dtype=torch.float32)
        last = (1.0 - g_f.view(1, Hk, 1)) * u[:, :, 0, :].float()
        return s_prev, last

    C = min(chunk_size, T)
    n_chunks = (T + C - 1) // C
    T_pad = n_chunks * C
    u_pad = F.pad(u, (0, 0, 0, T_pad - T)) if T_pad > T else u
    u_chunks = u_pad.view(B, Hk, n_chunks, C, Dg)

    idx, diff, end_off = _get_ema_grids(C, device)
    log_g = torch.log(g_f.clamp(min=1e-7)).view(Hk, 1, 1)
    one_minus_g = (1.0 - g_f).view(Hk, 1, 1)

    w_end = (1.0 - g_f).view(Hk, 1) * torch.exp(torch.log(g_f.clamp(min=1e-7)).view(Hk, 1) * end_off.view(1, C))
    if use_bf16_tc and u.is_cuda:
        chunk_ends = torch.einsum("hc,bhncd->bhnd", w_end.to(torch.bfloat16), u_chunks.to(torch.bfloat16)).float()
    else:
        chunk_ends = torch.einsum("hc,bhncd->bhnd", w_end, u_chunks.float())

    if n_chunks > 1:
        n_idx = torch.arange(n_chunks, device=device, dtype=torch.float32)
        n_diff = n_idx.unsqueeze(1) - n_idx.unsqueeze(0) - 1.0
        inter_mask = (n_idx.unsqueeze(1) > n_idx.unsqueeze(0)).unsqueeze(0)
        g_chunk = (g_f ** C).clamp(min=1e-12)
        inter_L = torch.where(
            inter_mask,
            torch.exp(torch.log(g_chunk).view(Hk, 1, 1) * n_diff.clamp(min=0.0).unsqueeze(0)),
            torch.zeros((Hk, n_chunks, n_chunks), device=device, dtype=torch.float32),
        )
        chunk_init = torch.einsum("hmn,bhnd->bhmd", inter_L, chunk_ends)
        last_state_pad = (g_chunk.view(1, Hk, 1) * chunk_init[:, :, -1, :]) + chunk_ends[:, :, -1, :]
    else:
        chunk_init = torch.zeros((B, Hk, 1, Dg), device=device, dtype=torch.float32)
        last_state_pad = chunk_ends[:, :, 0, :]

    strict_mask = (diff > 0).unsqueeze(0)
    intra_L = torch.where(
        strict_mask,
        one_minus_g * torch.exp(log_g * (diff - 1.0).clamp(min=0.0).unsqueeze(0)),
        torch.zeros((Hk, C, C), device=device, dtype=torch.float32),
    )
    if use_bf16_tc and u.is_cuda:
        intra_prev = torch.einsum("hij,bhnjd->bhnid", intra_L.to(torch.bfloat16), u_chunks.to(torch.bfloat16)).float()
    else:
        intra_prev = torch.einsum("hij,bhnjd->bhnid", intra_L, u_chunks.float())

    decay_in = torch.exp(torch.log(g_f.clamp(min=1e-7)).view(1, Hk, 1, 1, 1) * idx.view(1, 1, 1, C, 1))
    s_prev_pad = intra_prev + decay_in * chunk_init.unsqueeze(3)
    s_prev = s_prev_pad.reshape(B, Hk, T_pad, Dg)[:, :, :T, :]

    if T_pad == T:
        last_state = last_state_pad
    else:
        last_u = u[:, :, T - 1, :].float()
        last_state = g_f.view(1, Hk, 1) * s_prev[:, :, T - 1, :] + (1.0 - g_f.view(1, Hk, 1)) * last_u
    return s_prev, last_state


# ---------------------------------------------------------------------------
# 2. Fused Triton Kernels + `torch.compile`-Safe Custom Ops (`helical_audio`)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _audio_qkvu_124_4_fwd_kernel(
        QKV_ptr, C_ptr, LAM_ptr, F_ptr, Q_ptr, K_ptr, V_ptr,
        stride_qb, stride_qt, T,
        H_KV: tl.constexpr, G: tl.constexpr,
        scale_q, s_bf16, z_scale,
        ROTARY: tl.constexpr, SPLIT_BF16: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        pid_bhk = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = (pid_bhk // H_KV).to(tl.int64)
        hk = (pid_bhk % H_KV).to(tl.int64)
        H_Q: tl.constexpr = H_KV * G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_p = tl.arange(0, 64)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        is_content_qk = offs_p[None, :] < 62
        is_hi_pair = offs_p[None, :] == 62

        c_off = (b * H_KV + hk) * T + offs_t64
        c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        lam = tl.load(LAM_ptr + hk).to(tl.float32)

        if ROTARY:
            freq = tl.load(F_ptr + offs_p).to(tl.float32)
            phi = c[:, None] * freq[None, :]
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)
        else:
            cos_p = 1.0
            sin_p = 0.0

        z_full = (lam * c) * z_scale
        if SPLIT_BF16:
            z_hi = z_full.to(tl.bfloat16).to(tl.float32)
            z_lo = (z_full - z_hi).to(tl.bfloat16).to(tl.float32)
        else:
            z_hi = z_full
            z_lo = tl.zeros_like(z_full)
        z_pair = tl.where(is_hi_pair, z_hi[:, None], z_lo[:, None])

        row_base = b * stride_qb + offs_t64[:, None] * stride_qt
        p2 = (2 * offs_p[None, :]).to(tl.int64)

        k_in = row_base + (124 * H_Q + hk * 124) + p2
        k_out = ((b * H_KV + hk) * T + offs_t64[:, None]) * 128 + p2
        k0 = tl.load(QKV_ptr + k_in, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + k_in + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        tl.store(K_ptr + k_out, tl.where(is_content_qk, k0 * cos_p - k1 * sin_p, s_bf16), mask=mask)
        tl.store(K_ptr + k_out + 1, tl.where(is_content_qk, k0 * sin_p + k1 * cos_p, z_pair), mask=mask)

        v_in = row_base + (124 * (H_Q + H_KV) + hk * 128) + p2
        v0 = tl.load(QKV_ptr + v_in, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(QKV_ptr + v_in + 1, mask=mask, other=0.0).to(tl.float32)
        tl.store(V_ptr + k_out, v0 * cos_p + v1 * sin_p, mask=mask)
        tl.store(V_ptr + k_out + 1, -v0 * sin_p + v1 * cos_p, mask=mask)

        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            q_in = row_base + hq * 124 + p2
            q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
            q0 = tl.load(QKV_ptr + q_in, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            q1 = tl.load(QKV_ptr + q_in + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            qc0 = (q0 * cos_p - q1 * sin_p) * scale_q
            qc1 = (q0 * sin_p + q1 * cos_p) * scale_q
            tl.store(Q_ptr + q_out, tl.where(is_content_qk, qc0, -z_pair), mask=mask)
            tl.store(Q_ptr + q_out + 1, tl.where(is_content_qk, qc1, s_bf16), mask=mask)

    @triton.jit
    def _audio_qkvu_124_4_bwd_kernel(
        DQ_ptr, DK_ptr, DV_ptr, QKV_ptr, C_ptr, LAM_ptr, F_ptr,
        DQKV_ptr, DC_ptr, DLAM_ptr,
        stride_qb, stride_qt, stride_dqb, stride_dqt, T,
        H_KV: tl.constexpr, G: tl.constexpr,
        scale_q, z_scale, ROTARY: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        pid_bhk = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = (pid_bhk // H_KV).to(tl.int64)
        hk = (pid_bhk % H_KV).to(tl.int64)
        H_Q: tl.constexpr = H_KV * G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_p = tl.arange(0, 64)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        is_content_qk = offs_p[None, :] < 62
        is_hi_pair = offs_p[None, :] == 62

        c_off = (b * H_KV + hk) * T + offs_t64
        c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        lam = tl.load(LAM_ptr + hk).to(tl.float32)
        freq = tl.load(F_ptr + offs_p).to(tl.float32)

        if ROTARY:
            phi = c[:, None] * freq[None, :]
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)
        else:
            cos_p = 1.0
            sin_p = 0.0

        row_in = b * stride_qb + offs_t64[:, None] * stride_qt
        row_dout = b * stride_dqb + offs_t64[:, None] * stride_dqt
        p2 = (2 * offs_p[None, :]).to(tl.int64)

        k_off = (124 * H_Q + hk * 124) + p2
        k_out = ((b * H_KV + hk) * T + offs_t64[:, None]) * 128 + p2
        k0 = tl.load(QKV_ptr + row_in + k_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + row_in + k_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        dky0 = tl.load(DK_ptr + k_out, mask=mask, other=0.0).to(tl.float32)
        dky1 = tl.load(DK_ptr + k_out + 1, mask=mask, other=0.0).to(tl.float32)
        ky0 = k0 * cos_p - k1 * sin_p
        ky1 = k0 * sin_p + k1 * cos_p
        tl.store(DQKV_ptr + row_dout + k_off, dky0 * cos_p + dky1 * sin_p, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + row_dout + k_off + 1, -dky0 * sin_p + dky1 * cos_p, mask=mask & is_content_qk)

        v_off = (124 * (H_Q + H_KV) + hk * 128) + p2
        v0 = tl.load(QKV_ptr + row_in + v_off, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(QKV_ptr + row_in + v_off + 1, mask=mask, other=0.0).to(tl.float32)
        dvy0 = tl.load(DV_ptr + k_out, mask=mask, other=0.0).to(tl.float32)
        dvy1 = tl.load(DV_ptr + k_out + 1, mask=mask, other=0.0).to(tl.float32)
        vy0 = v0 * cos_p + v1 * sin_p
        vy1 = -v0 * sin_p + v1 * cos_p
        tl.store(DQKV_ptr + row_dout + v_off, dvy0 * cos_p - dvy1 * sin_p, mask=mask)
        tl.store(DQKV_ptr + row_dout + v_off + 1, dvy0 * sin_p + dvy1 * cos_p, mask=mask)

        if ROTARY:
            dphi_acc = tl.where(is_content_qk & mask, (dky1 * ky0 - dky0 * ky1) * freq[None, :], 0.0)
            dphi_acc += tl.where(mask, -(dvy1 * vy0 - dvy0 * vy1) * freq[None, :], 0.0)
        else:
            dphi_acc = tl.zeros([BLOCK_T, 64], dtype=tl.float32)
        dz_acc = tl.where(is_hi_pair & mask, dky1, 0.0)

        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            q_off = hq * 124 + p2
            q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
            q0 = tl.load(QKV_ptr + row_in + q_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            q1 = tl.load(QKV_ptr + row_in + q_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            dqy0 = tl.load(DQ_ptr + q_out, mask=mask, other=0.0).to(tl.float32)
            dqy1 = tl.load(DQ_ptr + q_out + 1, mask=mask, other=0.0).to(tl.float32)
            qy0 = (q0 * cos_p - q1 * sin_p) * scale_q
            qy1 = (q0 * sin_p + q1 * cos_p) * scale_q
            tl.store(DQKV_ptr + row_dout + q_off, (dqy0 * cos_p + dqy1 * sin_p) * scale_q, mask=mask & is_content_qk)
            tl.store(DQKV_ptr + row_dout + q_off + 1, (-dqy0 * sin_p + dqy1 * cos_p) * scale_q, mask=mask & is_content_qk)
            if ROTARY:
                dphi_acc += tl.where(is_content_qk & mask, (dqy1 * qy0 - dqy0 * qy1) * freq[None, :], 0.0)
            dz_acc += tl.where(is_hi_pair & mask, -dqy0, 0.0)

        dz_t = tl.sum(dz_acc, axis=1)
        dc_t = tl.sum(dphi_acc, axis=1) + dz_t * (lam * z_scale)
        tl.store(DC_ptr + c_off, dc_t, mask=mask_t)
        tl.atomic_add(DLAM_ptr + hk, tl.sum(dz_t * c * z_scale, axis=0))

    @triton.jit
    def _audio_out_rotary_128_fwd_kernel(
        X_ptr, C_ptr, F_ptr, Y_ptr, T,
        H_KV: tl.constexpr, G: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        pid_bhk = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = (pid_bhk // H_KV).to(tl.int64)
        hk = (pid_bhk % H_KV).to(tl.int64)
        H_Q: tl.constexpr = H_KV * G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_p = tl.arange(0, 64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        c = tl.load(C_ptr + (b * H_KV + hk) * T + offs_t64, mask=mask_t, other=0.0).to(tl.float32)
        freq = tl.load(F_ptr + offs_p).to(tl.float32)
        phi = c[:, None] * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        p2 = (2 * offs_p[None, :]).to(tl.int64)
        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            in_base = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
            out_base = ((b * T + offs_t64[:, None]) * H_Q + hq) * 128 + p2
            x0 = tl.load(X_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(X_ptr + in_base + 1, mask=mask, other=0.0).to(tl.float32)
            tl.store(Y_ptr + out_base, x0 * cos_p - x1 * sin_p, mask=mask)
            tl.store(Y_ptr + out_base + 1, x0 * sin_p + x1 * cos_p, mask=mask)

    @triton.jit
    def _audio_out_rotary_128_bwd_kernel(
        DY_ptr, X_ptr, C_ptr, F_ptr, DX_ptr, DC_ptr, T,
        H_KV: tl.constexpr, G: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        pid_bhk = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = (pid_bhk // H_KV).to(tl.int64)
        hk = (pid_bhk % H_KV).to(tl.int64)
        H_Q: tl.constexpr = H_KV * G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_p = tl.arange(0, 64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        c_off = (b * H_KV + hk) * T + offs_t64
        c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        freq = tl.load(F_ptr + offs_p).to(tl.float32)
        phi = c[:, None] * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        p2 = (2 * offs_p[None, :]).to(tl.int64)
        dphi_acc = tl.zeros([BLOCK_T, 64], dtype=tl.float32)
        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            in_base = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
            out_base = ((b * T + offs_t64[:, None]) * H_Q + hq) * 128 + p2
            x0 = tl.load(X_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(X_ptr + in_base + 1, mask=mask, other=0.0).to(tl.float32)
            dy0 = tl.load(DY_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
            dy1 = tl.load(DY_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
            y0 = x0 * cos_p - x1 * sin_p
            y1 = x0 * sin_p + x1 * cos_p
            tl.store(DX_ptr + in_base, dy0 * cos_p + dy1 * sin_p, mask=mask)
            tl.store(DX_ptr + in_base + 1, -dy0 * sin_p + dy1 * cos_p, mask=mask)
            dphi_acc += tl.where(mask, (dy1 * y0 - dy0 * y1) * freq[None, :], 0.0)

        tl.store(DC_ptr + c_off, tl.sum(dphi_acc, axis=1), mask=mask_t)

    @triton.jit
    def _audio_std_rope_128_fwd_kernel(
        QKV_ptr, F_ptr, Q_ptr, K_ptr, V_ptr, T,
        H_KV: tl.constexpr, G: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        pid_bhk = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = (pid_bhk // H_KV).to(tl.int64)
        hk = (pid_bhk % H_KV).to(tl.int64)
        H_Q: tl.constexpr = H_KV * G
        ROW_DIM: tl.constexpr = 128 * (H_Q + 2 * H_KV)

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_p = tl.arange(0, 64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        freq = tl.load(F_ptr + offs_p).to(tl.float32)
        phi = offs_t[:, None].to(tl.float32) * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        row_base = (b * T + offs_t64[:, None]) * ROW_DIM
        p2 = (2 * offs_p[None, :]).to(tl.int64)

        k_in = row_base + (128 * H_Q + hk * 128) + p2
        k_out = ((b * H_KV + hk) * T + offs_t64[:, None]) * 128 + p2
        k0 = tl.load(QKV_ptr + k_in, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + k_in + 1, mask=mask, other=0.0).to(tl.float32)
        tl.store(K_ptr + k_out, k0 * cos_p - k1 * sin_p, mask=mask)
        tl.store(K_ptr + k_out + 1, k0 * sin_p + k1 * cos_p, mask=mask)

        v_in = row_base + (128 * (H_Q + H_KV) + hk * 128) + p2
        tl.store(V_ptr + k_out, tl.load(QKV_ptr + v_in, mask=mask, other=0.0), mask=mask)
        tl.store(V_ptr + k_out + 1, tl.load(QKV_ptr + v_in + 1, mask=mask, other=0.0), mask=mask)

        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            q_in = row_base + hq * 128 + p2
            q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
            q0 = tl.load(QKV_ptr + q_in, mask=mask, other=0.0).to(tl.float32)
            q1 = tl.load(QKV_ptr + q_in + 1, mask=mask, other=0.0).to(tl.float32)
            tl.store(Q_ptr + q_out, q0 * cos_p - q1 * sin_p, mask=mask)
            tl.store(Q_ptr + q_out + 1, q0 * sin_p + q1 * cos_p, mask=mask)

    @triton.jit
    def _audio_std_rope_128_bwd_kernel(
        DQ_ptr, DK_ptr, DV_ptr, F_ptr, DQKV_ptr, T,
        H_KV: tl.constexpr, G: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        pid_bhk = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = (pid_bhk // H_KV).to(tl.int64)
        hk = (pid_bhk % H_KV).to(tl.int64)
        H_Q: tl.constexpr = H_KV * G
        ROW_DIM: tl.constexpr = 128 * (H_Q + 2 * H_KV)

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_p = tl.arange(0, 64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        freq = tl.load(F_ptr + offs_p).to(tl.float32)
        phi = offs_t[:, None].to(tl.float32) * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        row_base = (b * T + offs_t64[:, None]) * ROW_DIM
        p2 = (2 * offs_p[None, :]).to(tl.int64)

        k_in = row_base + (128 * H_Q + hk * 128) + p2
        k_out = ((b * H_KV + hk) * T + offs_t64[:, None]) * 128 + p2
        dky0 = tl.load(DK_ptr + k_out, mask=mask, other=0.0).to(tl.float32)
        dky1 = tl.load(DK_ptr + k_out + 1, mask=mask, other=0.0).to(tl.float32)
        tl.store(DQKV_ptr + k_in, dky0 * cos_p + dky1 * sin_p, mask=mask)
        tl.store(DQKV_ptr + k_in + 1, -dky0 * sin_p + dky1 * cos_p, mask=mask)

        v_in = row_base + (128 * (H_Q + H_KV) + hk * 128) + p2
        tl.store(DQKV_ptr + v_in, tl.load(DV_ptr + k_out, mask=mask, other=0.0), mask=mask)
        tl.store(DQKV_ptr + v_in + 1, tl.load(DV_ptr + k_out + 1, mask=mask, other=0.0), mask=mask)

        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            q_in = row_base + hq * 128 + p2
            q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
            dqy0 = tl.load(DQ_ptr + q_out, mask=mask, other=0.0).to(tl.float32)
            dqy1 = tl.load(DQ_ptr + q_out + 1, mask=mask, other=0.0).to(tl.float32)
            tl.store(DQKV_ptr + q_in, dqy0 * cos_p + dqy1 * sin_p, mask=mask)
            tl.store(DQKV_ptr + q_in + 1, -dqy0 * sin_p + dqy1 * cos_p, mask=mask)

    @triton.jit
    def _audio_decoupled_qkvu_124_4_fwd_kernel(
        QKV_ptr, C_ROT_ptr, D_FORG_ptr, F_ptr, Q_ptr, K_ptr, V_ptr,
        stride_qb, stride_qt, T,
        H_KV: tl.constexpr, G: tl.constexpr,
        scale_q, s_bf16, z_scale,
        SPLIT_BF16: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        """Decoupled helical forward: `C_ROT` drives Q/K/V rotary phases, `D_FORG` drives 14-bit Dekker channels."""
        pid_bhk = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = (pid_bhk // H_KV).to(tl.int64)
        hk = (pid_bhk % H_KV).to(tl.int64)
        H_Q: tl.constexpr = H_KV * G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_p = tl.arange(0, 64)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        is_content_qk = offs_p[None, :] < 62
        is_hi_pair = offs_p[None, :] == 62

        c_off = (b * H_KV + hk) * T + offs_t64
        c_rot = tl.load(C_ROT_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        d_forg = tl.load(D_FORG_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        freq = tl.load(F_ptr + offs_p).to(tl.float32)
        phi = c_rot[:, None] * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        z_full = d_forg * z_scale
        if SPLIT_BF16:
            z_hi = z_full.to(tl.bfloat16).to(tl.float32)
            z_lo = (z_full - z_hi).to(tl.bfloat16).to(tl.float32)
        else:
            z_hi = z_full
            z_lo = tl.zeros_like(z_full)
        z_pair = tl.where(is_hi_pair, z_hi[:, None], z_lo[:, None])

        row_base = b * stride_qb + offs_t64[:, None] * stride_qt
        p2 = (2 * offs_p[None, :]).to(tl.int64)

        k_in = row_base + (124 * H_Q + hk * 124) + p2
        k_out = ((b * H_KV + hk) * T + offs_t64[:, None]) * 128 + p2
        k0 = tl.load(QKV_ptr + k_in, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + k_in + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        tl.store(K_ptr + k_out, tl.where(is_content_qk, k0 * cos_p - k1 * sin_p, s_bf16), mask=mask)
        tl.store(K_ptr + k_out + 1, tl.where(is_content_qk, k0 * sin_p + k1 * cos_p, z_pair), mask=mask)

        v_in = row_base + (124 * (H_Q + H_KV) + hk * 128) + p2
        v0 = tl.load(QKV_ptr + v_in, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(QKV_ptr + v_in + 1, mask=mask, other=0.0).to(tl.float32)
        tl.store(V_ptr + k_out, v0 * cos_p + v1 * sin_p, mask=mask)
        tl.store(V_ptr + k_out + 1, -v0 * sin_p + v1 * cos_p, mask=mask)

        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            q_in = row_base + hq * 124 + p2
            q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
            q0 = tl.load(QKV_ptr + q_in, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            q1 = tl.load(QKV_ptr + q_in + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            qc0 = (q0 * cos_p - q1 * sin_p) * scale_q
            qc1 = (q0 * sin_p + q1 * cos_p) * scale_q
            tl.store(Q_ptr + q_out, tl.where(is_content_qk, qc0, -z_pair), mask=mask)
            tl.store(Q_ptr + q_out + 1, tl.where(is_content_qk, qc1, s_bf16), mask=mask)

    @triton.jit
    def _audio_decoupled_qkvu_124_4_bwd_kernel(
        DQ_ptr, DK_ptr, DV_ptr, QKV_ptr, C_ROT_ptr, F_ptr,
        DQKV_ptr, DC_ROT_ptr, DD_FORG_ptr,
        stride_qb, stride_qt, stride_dqb, stride_dqt, T,
        H_KV: tl.constexpr, G: tl.constexpr,
        scale_q, z_scale, BLOCK_T: tl.constexpr,
    ):
        pid_bhk = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = (pid_bhk // H_KV).to(tl.int64)
        hk = (pid_bhk % H_KV).to(tl.int64)
        H_Q: tl.constexpr = H_KV * G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_p = tl.arange(0, 64)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        is_content_qk = offs_p[None, :] < 62
        is_hi_pair = offs_p[None, :] == 62

        c_off = (b * H_KV + hk) * T + offs_t64
        c_rot = tl.load(C_ROT_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        freq = tl.load(F_ptr + offs_p).to(tl.float32)
        phi = c_rot[:, None] * freq[None, :]
        cos_p = tl.cos(phi)
        sin_p = tl.sin(phi)

        row_in = b * stride_qb + offs_t64[:, None] * stride_qt
        row_dout = b * stride_dqb + offs_t64[:, None] * stride_dqt
        p2 = (2 * offs_p[None, :]).to(tl.int64)

        k_off = (124 * H_Q + hk * 124) + p2
        k_out = ((b * H_KV + hk) * T + offs_t64[:, None]) * 128 + p2
        k0 = tl.load(QKV_ptr + row_in + k_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + row_in + k_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        dky0 = tl.load(DK_ptr + k_out, mask=mask, other=0.0).to(tl.float32)
        dky1 = tl.load(DK_ptr + k_out + 1, mask=mask, other=0.0).to(tl.float32)
        ky0 = k0 * cos_p - k1 * sin_p
        ky1 = k0 * sin_p + k1 * cos_p
        tl.store(DQKV_ptr + row_dout + k_off, dky0 * cos_p + dky1 * sin_p, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + row_dout + k_off + 1, -dky0 * sin_p + dky1 * cos_p, mask=mask & is_content_qk)

        v_off = (124 * (H_Q + H_KV) + hk * 128) + p2
        v0 = tl.load(QKV_ptr + row_in + v_off, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(QKV_ptr + row_in + v_off + 1, mask=mask, other=0.0).to(tl.float32)
        dvy0 = tl.load(DV_ptr + k_out, mask=mask, other=0.0).to(tl.float32)
        dvy1 = tl.load(DV_ptr + k_out + 1, mask=mask, other=0.0).to(tl.float32)
        vy0 = v0 * cos_p + v1 * sin_p
        vy1 = -v0 * sin_p + v1 * cos_p
        tl.store(DQKV_ptr + row_dout + v_off, dvy0 * cos_p - dvy1 * sin_p, mask=mask)
        tl.store(DQKV_ptr + row_dout + v_off + 1, dvy0 * sin_p + dvy1 * cos_p, mask=mask)

        dphi_acc = tl.where(is_content_qk & mask, (dky1 * ky0 - dky0 * ky1) * freq[None, :], 0.0)
        dphi_acc += tl.where(mask, -(dvy1 * vy0 - dvy0 * vy1) * freq[None, :], 0.0)
        dz_acc = tl.where(is_hi_pair & mask, dky1, 0.0)

        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            q_off = hq * 124 + p2
            q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
            q0 = tl.load(QKV_ptr + row_in + q_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            q1 = tl.load(QKV_ptr + row_in + q_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            dqy0 = tl.load(DQ_ptr + q_out, mask=mask, other=0.0).to(tl.float32)
            dqy1 = tl.load(DQ_ptr + q_out + 1, mask=mask, other=0.0).to(tl.float32)
            qy0 = (q0 * cos_p - q1 * sin_p) * scale_q
            qy1 = (q0 * sin_p + q1 * cos_p) * scale_q
            tl.store(DQKV_ptr + row_dout + q_off, (dqy0 * cos_p + dqy1 * sin_p) * scale_q, mask=mask & is_content_qk)
            tl.store(DQKV_ptr + row_dout + q_off + 1, (-dqy0 * sin_p + dqy1 * cos_p) * scale_q, mask=mask & is_content_qk)
            dphi_acc += tl.where(is_content_qk & mask, (dqy1 * qy0 - dqy0 * qy1) * freq[None, :], 0.0)
            dz_acc += tl.where(is_hi_pair & mask, -dqy0, 0.0)

        tl.store(DC_ROT_ptr + c_off, tl.sum(dphi_acc, axis=1), mask=mask_t)
        tl.store(DD_FORG_ptr + c_off, tl.sum(dz_acc, axis=1) * z_scale, mask=mask_t)


def _pytorch_qkvu_124_4_ref(
    qkv_part: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
    split_bf16: bool,
    rotary_enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv_part.shape
    g_rep = h_q // h_kv
    q_raw, k_raw, v_raw = qkv_part.split([124 * h_q, 124 * h_kv, 128 * h_kv], dim=-1)
    if rotary_enabled:
        q_c = q_raw.view(B, T, h_q, 62, 2).permute(0, 2, 1, 3, 4)
        k_c = k_raw.view(B, T, h_kv, 62, 2).permute(0, 2, 1, 3, 4)
        v_c = v_raw.view(B, T, h_kv, 64, 2).permute(0, 2, 1, 3, 4)

        phi_64 = clock_f32.unsqueeze(-1) * inv_freq_f32.view(1, 1, 1, 64)
        cos_kv, sin_kv = torch.cos(phi_64), torch.sin(phi_64)
        cos_q = cos_kv[:, :, :, :62].repeat_interleave(g_rep, dim=1)
        sin_q = sin_kv[:, :, :, :62].repeat_interleave(g_rep, dim=1)

        qf = q_c.float()
        q_rot = torch.stack(
            [(qf[..., 0] * cos_q - qf[..., 1] * sin_q) * Q_SCALE_124_TO_128,
             (qf[..., 0] * sin_q + qf[..., 1] * cos_q) * Q_SCALE_124_TO_128],
            dim=-1,
        ).flatten(-2).to(qkv_part.dtype)

        kf = k_c.float()
        ck, sk = cos_kv[:, :, :, :62], sin_kv[:, :, :, :62]
        k_rot = torch.stack([kf[..., 0] * ck - kf[..., 1] * sk, kf[..., 0] * sk + kf[..., 1] * ck], dim=-1).flatten(-2).to(qkv_part.dtype)

        vf = v_c.float()
        v_rot = torch.stack([vf[..., 0] * cos_kv + vf[..., 1] * sin_kv, -vf[..., 0] * sin_kv + vf[..., 1] * cos_kv], dim=-1).flatten(-2).to(qkv_part.dtype)
    else:
        q_rot = (q_raw.view(B, T, h_q, 124).transpose(1, 2).float() * Q_SCALE_124_TO_128).to(qkv_part.dtype)
        k_rot = k_raw.view(B, T, h_kv, 124).transpose(1, 2)
        v_rot = v_raw.view(B, T, h_kv, 128).transpose(1, 2)

    z = (lambdas_f32.view(1, h_kv, 1) * clock_f32) * Z_SCALE_128
    if split_bf16:
        z_hi_v = z.to(torch.bfloat16).float()
        z_hi = z + (z_hi_v - z).detach()
        z_lo = (z - z_hi_v).to(torch.bfloat16).float().detach()
    else:
        z_hi = z
        z_lo = torch.zeros_like(z)

    s_t = torch.full_like(z_hi, S_BF16_ANCHOR)
    k_tail = torch.stack([s_t, z_hi, s_t, z_lo], dim=-1).to(qkv_part.dtype)
    q_tail = torch.stack([-z_hi, s_t, -z_lo, s_t], dim=-1).to(qkv_part.dtype).repeat_interleave(g_rep, dim=1)
    return (
        torch.cat([q_rot, q_tail], dim=-1).contiguous(),
        torch.cat([k_rot, k_tail], dim=-1).contiguous(),
        v_rot.clone(memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("helical_audio::qkvu_124_4_fwd", mutates_args=())
def _audio_qkvu_124_4_fwd_op(
    qkv_part: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
    split_bf16: bool,
    rotary_enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if HAS_TRITON and qkv_part.is_cuda and qkv_part.stride(-1) == 1:
        B, T, _ = qkv_part.shape
        G = h_q // h_kv
        q_out = torch.empty((B, h_q, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        k_out = torch.empty((B, h_kv, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        v_out = torch.empty((B, h_kv, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _audio_qkvu_124_4_fwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            qkv_part, clock_f32.contiguous(), lambdas_f32.contiguous(), inv_freq_f32.contiguous(),
            q_out, k_out, v_out,
            qkv_part.stride(0), qkv_part.stride(1), T=T, H_KV=h_kv, G=G,
            scale_q=Q_SCALE_124_TO_128, s_bf16=S_BF16_ANCHOR, z_scale=Z_SCALE_128,
            ROTARY=bool(rotary_enabled), SPLIT_BF16=split_bf16, BLOCK_T=BLOCK_T,
        )
        return q_out, k_out, v_out
    return _pytorch_qkvu_124_4_ref(
        qkv_part, clock_f32, lambdas_f32, inv_freq_f32, h_q, h_kv, split_bf16, rotary_enabled=rotary_enabled
    )


@_audio_qkvu_124_4_fwd_op.register_fake
def _(qkv_part, clock_f32, lambdas_f32, inv_freq_f32, h_q, h_kv, split_bf16, rotary_enabled=True):
    B, T, _ = qkv_part.shape
    return (qkv_part.new_empty((B, h_q, T, 128)), qkv_part.new_empty((B, h_kv, T, 128)), qkv_part.new_empty((B, h_kv, T, 128)))


@torch.library.custom_op("helical_audio::qkvu_124_4_bwd", mutates_args=())
def _audio_qkvu_124_4_bwd_op(
    dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
    qkv_part: torch.Tensor, clock_f32: torch.Tensor, lambdas_f32: torch.Tensor, inv_freq_f32: torch.Tensor,
    h_q: int, h_kv: int, split_bf16: bool, rotary_enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if HAS_TRITON and qkv_part.is_cuda and qkv_part.stride(-1) == 1:
        B, T, qkv_dim = qkv_part.shape
        G = h_q // h_kv
        c_c = clock_f32.contiguous()
        l_c = lambdas_f32.contiguous()
        dqkv = torch.empty((B, T, qkv_dim), device=qkv_part.device, dtype=qkv_part.dtype)
        dc = torch.empty_like(c_c, dtype=torch.float32)
        dlam = torch.zeros_like(l_c, dtype=torch.float32)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _audio_qkvu_124_4_bwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            dq.contiguous(), dk.contiguous(), dv.contiguous(),
            qkv_part, c_c, l_c, inv_freq_f32.contiguous(),
            dqkv, dc, dlam,
            qkv_part.stride(0), qkv_part.stride(1), dqkv.stride(0), dqkv.stride(1),
            T=T, H_KV=h_kv, G=G, scale_q=Q_SCALE_124_TO_128, z_scale=Z_SCALE_128,
            ROTARY=bool(rotary_enabled), BLOCK_T=BLOCK_T,
        )
        return dqkv, dc.to(clock_f32.dtype), dlam.to(lambdas_f32.dtype)
    B, T, _ = qkv_part.shape
    G = h_q // h_kv
    q_raw, k_raw, v_raw = qkv_part.split([124 * h_q, 124 * h_kv, 128 * h_kv], dim=-1)
    if rotary_enabled:
        q_c = q_raw.view(B, T, h_q, 62, 2).permute(0, 2, 1, 3, 4).float()
        k_c = k_raw.view(B, T, h_kv, 62, 2).permute(0, 2, 1, 3, 4).float()
        v_c = v_raw.view(B, T, h_kv, 64, 2).permute(0, 2, 1, 3, 4).float()
        phi_64 = clock_f32.unsqueeze(-1) * inv_freq_f32.view(1, 1, 1, 64)
        cos_kv, sin_kv = torch.cos(phi_64), torch.sin(phi_64)
        cos_q = cos_kv[:, :, :, :62].repeat_interleave(G, dim=1)
        sin_q = sin_kv[:, :, :, :62].repeat_interleave(G, dim=1)
        dq_rot = dq[:, :, :, :124].view(B, h_q, T, 62, 2).float()
        dk_rot = dk[:, :, :, :124].view(B, h_kv, T, 62, 2).float()
        dv_rot = dv.view(B, h_kv, T, 64, 2).float()

        qy0 = (q_c[..., 0] * cos_q - q_c[..., 1] * sin_q) * Q_SCALE_124_TO_128
        qy1 = (q_c[..., 0] * sin_q + q_c[..., 1] * cos_q) * Q_SCALE_124_TO_128
        dq_in = torch.stack(
            [(dq_rot[..., 0] * cos_q + dq_rot[..., 1] * sin_q) * Q_SCALE_124_TO_128,
             (-dq_rot[..., 0] * sin_q + dq_rot[..., 1] * cos_q) * Q_SCALE_124_TO_128],
            dim=-1,
        ).flatten(-2).transpose(1, 2).reshape(B, T, 124 * h_q)

        ck, sk = cos_kv[:, :, :, :62], sin_kv[:, :, :, :62]
        ky0, ky1 = k_c[..., 0] * ck - k_c[..., 1] * sk, k_c[..., 0] * sk + k_c[..., 1] * ck
        dk_in = torch.stack(
            [dk_rot[..., 0] * ck + dk_rot[..., 1] * sk, -dk_rot[..., 0] * sk + dk_rot[..., 1] * ck], dim=-1
        ).flatten(-2).transpose(1, 2).reshape(B, T, 124 * h_kv)

        vy0, vy1 = v_c[..., 0] * cos_kv + v_c[..., 1] * sin_kv, -v_c[..., 0] * sin_kv + v_c[..., 1] * cos_kv
        dv_in = torch.stack(
            [dv_rot[..., 0] * cos_kv - dv_rot[..., 1] * sin_kv, dv_rot[..., 0] * sin_kv + dv_rot[..., 1] * cos_kv],
            dim=-1,
        ).flatten(-2).transpose(1, 2).reshape(B, T, 128 * h_kv)

        f62 = inv_freq_f32[:62].view(1, 1, 1, 62)
        f64 = inv_freq_f32.view(1, 1, 1, 64)
        dc_rot = (
            ((dq_rot[..., 1] * qy0 - dq_rot[..., 0] * qy1) * f62).sum(dim=-1).view(B, h_kv, G, T).sum(dim=2)
            + ((dk_rot[..., 1] * ky0 - dk_rot[..., 0] * ky1) * f62).sum(dim=-1)
            - ((dv_rot[..., 1] * vy0 - dv_rot[..., 0] * vy1) * f64).sum(dim=-1)
        )
    else:
        dq_in = (dq[:, :, :, :124].float() * Q_SCALE_124_TO_128).transpose(1, 2).reshape(B, T, 124 * h_q)
        dk_in = dk[:, :, :, :124].float().transpose(1, 2).reshape(B, T, 124 * h_kv)
        dv_in = dv.float().transpose(1, 2).reshape(B, T, 128 * h_kv)
        dc_rot = 0.0

    dz = -dq[:, :, :, 124].float().view(B, h_kv, G, T).sum(dim=2) + dk[:, :, :, 125].float()
    dc = dc_rot + dz * (lambdas_f32.view(1, h_kv, 1) * Z_SCALE_128)
    dlam = (dz * clock_f32 * Z_SCALE_128).sum(dim=(0, 2))
    dqkv = torch.cat([dq_in, dk_in, dv_in], dim=-1).to(qkv_part.dtype).contiguous()
    return dqkv, dc.to(clock_f32.dtype).contiguous(), dlam.to(lambdas_f32.dtype).contiguous()


@_audio_qkvu_124_4_bwd_op.register_fake
def _(dq, dk, dv, qkv_part, clock_f32, lambdas_f32, inv_freq_f32, h_q, h_kv, split_bf16, rotary_enabled=True):
    return (
        torch.empty_like(qkv_part, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, memory_format=torch.contiguous_format),
        torch.empty_like(lambdas_f32, memory_format=torch.contiguous_format),
    )


def _audio_qkvu_setup_ctx(ctx, inputs, output):
    qkv_part, clock_f32, lambdas_f32, inv_freq_f32, h_q, h_kv, split_bf16, rotary_enabled = inputs
    ctx.save_for_backward(qkv_part, clock_f32, lambdas_f32, inv_freq_f32)
    ctx.h_q, ctx.h_kv, ctx.split_bf16, ctx.rotary_enabled = h_q, h_kv, split_bf16, rotary_enabled


def _audio_qkvu_bwd(ctx, dq, dk, dv):
    qkv_part, clock_f32, lambdas_f32, inv_freq_f32 = ctx.saved_tensors
    dqkv, dc, dlam = _audio_qkvu_124_4_bwd_op(
        dq, dk, dv, qkv_part, clock_f32, lambdas_f32, inv_freq_f32,
        ctx.h_q, ctx.h_kv, ctx.split_bf16, ctx.rotary_enabled,
    )
    return dqkv, dc, dlam, None, None, None, None, None


_audio_qkvu_124_4_fwd_op.register_autograd(_audio_qkvu_bwd, setup_context=_audio_qkvu_setup_ctx)


@torch.library.custom_op("helical_audio::out_rotary_128_fwd", mutates_args=())
def _audio_out_rotary_128_fwd_op(
    attn_out: torch.Tensor, clock_f32: torch.Tensor, inv_freq_f32: torch.Tensor
) -> torch.Tensor:
    B, Hq, T, _ = attn_out.shape
    Hkv = clock_f32.shape[1]
    G = Hq // Hkv
    if HAS_TRITON and attn_out.is_cuda:
        y_out = torch.empty((B, T, Hq * 128), device=attn_out.device, dtype=attn_out.dtype)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _audio_out_rotary_128_fwd_kernel[(B * Hkv, triton.cdiv(T, BLOCK_T))](
            attn_out.contiguous(), clock_f32.contiguous(), inv_freq_f32.contiguous(),
            y_out, T=T, H_KV=Hkv, G=G, BLOCK_T=BLOCK_T,
        )
        return y_out
    phi = clock_f32.unsqueeze(-1) * inv_freq_f32.view(1, 1, 1, 64)
    cos_q, sin_q = torch.cos(phi).repeat_interleave(G, dim=1), torch.sin(phi).repeat_interleave(G, dim=1)
    xf = attn_out.view(B, Hq, T, 64, 2).float()
    return (
        torch.stack([xf[..., 0] * cos_q - xf[..., 1] * sin_q, xf[..., 0] * sin_q + xf[..., 1] * cos_q], dim=-1)
        .flatten(-2).to(attn_out.dtype).transpose(1, 2).contiguous().view(B, T, Hq * 128)
    )


@_audio_out_rotary_128_fwd_op.register_fake
def _(attn_out, clock_f32, inv_freq_f32):
    B, Hq, T, _ = attn_out.shape
    return attn_out.new_empty((B, T, Hq * 128))


@torch.library.custom_op("helical_audio::out_rotary_128_bwd", mutates_args=())
def _audio_out_rotary_128_bwd_op(
    dy_btd: torch.Tensor, attn_out: torch.Tensor, clock_f32: torch.Tensor, inv_freq_f32: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    B, Hq, T, _ = attn_out.shape
    Hkv = clock_f32.shape[1]
    G = Hq // Hkv
    if HAS_TRITON and attn_out.is_cuda:
        x_c, c_c = attn_out.contiguous(), clock_f32.contiguous()
        dx = torch.empty_like(x_c)
        dc = torch.empty_like(c_c, dtype=torch.float32)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _audio_out_rotary_128_bwd_kernel[(B * Hkv, triton.cdiv(T, BLOCK_T))](
            dy_btd.contiguous(), x_c, c_c, inv_freq_f32.contiguous(), dx, dc,
            T=T, H_KV=Hkv, G=G, BLOCK_T=BLOCK_T,
        )
        return dx, dc.to(clock_f32.dtype)
    phi = clock_f32.unsqueeze(-1) * inv_freq_f32.view(1, 1, 1, 64)
    cos_q, sin_q = torch.cos(phi).repeat_interleave(G, dim=1), torch.sin(phi).repeat_interleave(G, dim=1)
    xf = attn_out.view(B, Hq, T, 64, 2).float()
    dyf = dy_btd.view(B, T, Hq, 64, 2).transpose(1, 2).float()
    y0, y1 = xf[..., 0] * cos_q - xf[..., 1] * sin_q, xf[..., 0] * sin_q + xf[..., 1] * cos_q
    dx = torch.stack([dyf[..., 0] * cos_q + dyf[..., 1] * sin_q, -dyf[..., 0] * sin_q + dyf[..., 1] * cos_q], dim=-1).flatten(-2).to(attn_out.dtype).contiguous()
    dc = ((dyf[..., 1] * y0 - dyf[..., 0] * y1) * inv_freq_f32.view(1, 1, 1, 64)).sum(dim=-1).view(B, Hkv, G, T).sum(dim=2).to(clock_f32.dtype).contiguous()
    return dx, dc


@_audio_out_rotary_128_bwd_op.register_fake
def _(dy_btd, attn_out, clock_f32, inv_freq_f32):
    return (torch.empty_like(attn_out, memory_format=torch.contiguous_format), torch.empty_like(clock_f32, memory_format=torch.contiguous_format))


def _audio_out_setup_ctx(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _audio_out_bwd(ctx, dy):
    attn_out, clock_f32, inv_freq_f32 = ctx.saved_tensors
    dx, dc = _audio_out_rotary_128_bwd_op(dy, attn_out, clock_f32, inv_freq_f32)
    return dx, dc, None


_audio_out_rotary_128_fwd_op.register_autograd(_audio_out_bwd, setup_context=_audio_out_setup_ctx)


@torch.library.custom_op("helical_audio::std_rope_128_fwd", mutates_args=())
def _audio_std_rope_128_fwd_op(
    qkv: torch.Tensor, inv_freq_f32: torch.Tensor, h_q: int, h_kv: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    if HAS_TRITON and qkv.is_cuda:
        G = h_q // h_kv
        q_out = torch.empty((B, h_q, T, 128), device=qkv.device, dtype=qkv.dtype)
        k_out = torch.empty((B, h_kv, T, 128), device=qkv.device, dtype=qkv.dtype)
        v_out = torch.empty((B, h_kv, T, 128), device=qkv.device, dtype=qkv.dtype)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _audio_std_rope_128_fwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            qkv.contiguous(), inv_freq_f32.contiguous(), q_out, k_out, v_out,
            T=T, H_KV=h_kv, G=G, BLOCK_T=BLOCK_T,
        )
        return q_out, k_out, v_out
    q_r, k_r, v_r = qkv.split([128 * h_q, 128 * h_kv, 128 * h_kv], dim=-1)
    pos = torch.arange(T, device=qkv.device, dtype=torch.float32).view(1, 1, T, 1)
    phi = pos * inv_freq_f32.view(1, 1, 1, 64)
    cos_p, sin_p = torch.cos(phi), torch.sin(phi)
    qf = q_r.view(B, T, h_q, 64, 2).permute(0, 2, 1, 3, 4).float()
    kf = k_r.view(B, T, h_kv, 64, 2).permute(0, 2, 1, 3, 4).float()
    q_rot = torch.stack([qf[..., 0] * cos_p - qf[..., 1] * sin_p, qf[..., 0] * sin_p + qf[..., 1] * cos_p], dim=-1).flatten(-2)
    k_rot = torch.stack([kf[..., 0] * cos_p - kf[..., 1] * sin_p, kf[..., 0] * sin_p + kf[..., 1] * cos_p], dim=-1).flatten(-2)
    v_out = v_r.view(B, T, h_kv, 128).transpose(1, 2).clone(memory_format=torch.contiguous_format)
    return q_rot.to(qkv.dtype).contiguous(), k_rot.to(qkv.dtype).contiguous(), v_out


@_audio_std_rope_128_fwd_op.register_fake
def _(qkv, inv_freq_f32, h_q, h_kv):
    B, T, _ = qkv.shape
    return qkv.new_empty((B, h_q, T, 128)), qkv.new_empty((B, h_kv, T, 128)), qkv.new_empty((B, h_kv, T, 128))


@torch.library.custom_op("helical_audio::std_rope_128_bwd", mutates_args=())
def _audio_std_rope_128_bwd_op(
    dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor, inv_freq_f32: torch.Tensor, h_q: int, h_kv: int
) -> torch.Tensor:
    B, _, T, _ = dq.shape
    row_dim = 128 * (h_q + 2 * h_kv)
    if HAS_TRITON and dq.is_cuda:
        G = h_q // h_kv
        dqkv = torch.empty((B, T, row_dim), device=dq.device, dtype=dq.dtype)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _audio_std_rope_128_bwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            dq.contiguous(), dk.contiguous(), dv.contiguous(), inv_freq_f32.contiguous(),
            dqkv, T=T, H_KV=h_kv, G=G, BLOCK_T=BLOCK_T,
        )
        return dqkv
    pos = torch.arange(T, device=dq.device, dtype=torch.float32).view(1, 1, T, 1)
    phi = pos * inv_freq_f32.view(1, 1, 1, 64)
    cos_p, sin_p = torch.cos(phi), torch.sin(phi)
    dqf = dq.view(B, h_q, T, 64, 2).float()
    dkf = dk.view(B, h_kv, T, 64, 2).float()
    dq_in = torch.stack([dqf[..., 0] * cos_p + dqf[..., 1] * sin_p, -dqf[..., 0] * sin_p + dqf[..., 1] * cos_p], dim=-1).flatten(-2)
    dk_in = torch.stack([dkf[..., 0] * cos_p + dkf[..., 1] * sin_p, -dkf[..., 0] * sin_p + dkf[..., 1] * cos_p], dim=-1).flatten(-2)
    return torch.cat(
        [dq_in.transpose(1, 2).reshape(B, T, 128 * h_q), dk_in.transpose(1, 2).reshape(B, T, 128 * h_kv), dv.transpose(1, 2).reshape(B, T, 128 * h_kv)],
        dim=-1,
    ).to(dq.dtype).contiguous()


@_audio_std_rope_128_bwd_op.register_fake
def _(dq, dk, dv, inv_freq_f32, h_q, h_kv):
    B, _, T, _ = dq.shape
    return dq.new_empty((B, T, 128 * (h_q + 2 * h_kv)))


def _audio_std_setup_ctx(ctx, inputs, output):
    qkv, inv_freq_f32, h_q, h_kv = inputs
    ctx.save_for_backward(inv_freq_f32)
    ctx.h_q, ctx.h_kv = h_q, h_kv


def _audio_std_bwd(ctx, dq, dk, dv):
    (inv_freq_f32,) = ctx.saved_tensors
    return _audio_std_rope_128_bwd_op(dq, dk, dv, inv_freq_f32, ctx.h_q, ctx.h_kv), None, None, None


_audio_std_rope_128_fwd_op.register_autograd(_audio_std_bwd, setup_context=_audio_std_setup_ctx)


def _pytorch_decoupled_qkvu_124_4_ref(
    qkv_part: torch.Tensor,
    c_rot_f32: torch.Tensor,
    d_forg_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
    split_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv_part.shape
    g_rep = h_q // h_kv
    q_raw, k_raw, v_raw = qkv_part.split([124 * h_q, 124 * h_kv, 128 * h_kv], dim=-1)
    q_c = q_raw.view(B, T, h_q, 62, 2).permute(0, 2, 1, 3, 4)
    k_c = k_raw.view(B, T, h_kv, 62, 2).permute(0, 2, 1, 3, 4)
    v_c = v_raw.view(B, T, h_kv, 64, 2).permute(0, 2, 1, 3, 4)

    phi_64 = c_rot_f32.unsqueeze(-1) * inv_freq_f32.view(1, 1, 1, 64)
    cos_kv, sin_kv = torch.cos(phi_64), torch.sin(phi_64)
    cos_q = cos_kv[:, :, :, :62].repeat_interleave(g_rep, dim=1)
    sin_q = sin_kv[:, :, :, :62].repeat_interleave(g_rep, dim=1)

    qf = q_c.float()
    q_rot = torch.stack(
        [(qf[..., 0] * cos_q - qf[..., 1] * sin_q) * Q_SCALE_124_TO_128,
         (qf[..., 0] * sin_q + qf[..., 1] * cos_q) * Q_SCALE_124_TO_128],
        dim=-1,
    ).flatten(-2).to(qkv_part.dtype)

    kf = k_c.float()
    ck, sk = cos_kv[:, :, :, :62], sin_kv[:, :, :, :62]
    k_rot = torch.stack([kf[..., 0] * ck - kf[..., 1] * sk, kf[..., 0] * sk + kf[..., 1] * ck], dim=-1).flatten(-2).to(qkv_part.dtype)

    vf = v_c.float()
    v_rot = torch.stack([vf[..., 0] * cos_kv + vf[..., 1] * sin_kv, -vf[..., 0] * sin_kv + vf[..., 1] * cos_kv], dim=-1).flatten(-2).to(qkv_part.dtype)

    z = d_forg_f32 * Z_SCALE_128
    if split_bf16:
        z_hi_v = z.to(torch.bfloat16).float()
        z_hi = z + (z_hi_v - z).detach()
        z_lo = (z - z_hi_v).to(torch.bfloat16).float().detach()
    else:
        z_hi = z
        z_lo = torch.zeros_like(z)

    s_t = torch.full_like(z_hi, S_BF16_ANCHOR)
    k_tail = torch.stack([s_t, z_hi, s_t, z_lo], dim=-1).to(qkv_part.dtype)
    q_tail = torch.stack([-z_hi, s_t, -z_lo, s_t], dim=-1).to(qkv_part.dtype).repeat_interleave(g_rep, dim=1)
    return (
        torch.cat([q_rot, q_tail], dim=-1).contiguous(),
        torch.cat([k_rot, k_tail], dim=-1).contiguous(),
        v_rot.clone(memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("helical_audio::decoupled_qkvu_124_4_fwd", mutates_args=())
def _audio_decoupled_qkvu_124_4_fwd_op(
    qkv_part: torch.Tensor,
    c_rot_f32: torch.Tensor,
    d_forg_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
    split_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if HAS_TRITON and qkv_part.is_cuda and qkv_part.stride(-1) == 1:
        B, T, _ = qkv_part.shape
        G = h_q // h_kv
        q_out = torch.empty((B, h_q, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        k_out = torch.empty((B, h_kv, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        v_out = torch.empty((B, h_kv, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _audio_decoupled_qkvu_124_4_fwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            qkv_part, c_rot_f32.contiguous(), d_forg_f32.contiguous(), inv_freq_f32.contiguous(),
            q_out, k_out, v_out,
            qkv_part.stride(0), qkv_part.stride(1), T=T, H_KV=h_kv, G=G,
            scale_q=Q_SCALE_124_TO_128, s_bf16=S_BF16_ANCHOR, z_scale=Z_SCALE_128,
            SPLIT_BF16=split_bf16, BLOCK_T=BLOCK_T,
        )
        return q_out, k_out, v_out
    return _pytorch_decoupled_qkvu_124_4_ref(qkv_part, c_rot_f32, d_forg_f32, inv_freq_f32, h_q, h_kv, split_bf16)


@_audio_decoupled_qkvu_124_4_fwd_op.register_fake
def _(qkv_part, c_rot_f32, d_forg_f32, inv_freq_f32, h_q, h_kv, split_bf16):
    B, T, _ = qkv_part.shape
    return (qkv_part.new_empty((B, h_q, T, 128)), qkv_part.new_empty((B, h_kv, T, 128)), qkv_part.new_empty((B, h_kv, T, 128)))


@torch.library.custom_op("helical_audio::decoupled_qkvu_124_4_bwd", mutates_args=())
def _audio_decoupled_qkvu_124_4_bwd_op(
    dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
    qkv_part: torch.Tensor, c_rot_f32: torch.Tensor, inv_freq_f32: torch.Tensor,
    h_q: int, h_kv: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if HAS_TRITON and qkv_part.is_cuda and qkv_part.stride(-1) == 1:
        B, T, qkv_dim = qkv_part.shape
        G = h_q // h_kv
        c_c = c_rot_f32.contiguous()
        dqkv = torch.empty((B, T, qkv_dim), device=qkv_part.device, dtype=qkv_part.dtype)
        dc_rot = torch.empty_like(c_c, dtype=torch.float32)
        dd_forg = torch.empty_like(c_c, dtype=torch.float32)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _audio_decoupled_qkvu_124_4_bwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            dq.contiguous(), dk.contiguous(), dv.contiguous(),
            qkv_part, c_c, inv_freq_f32.contiguous(),
            dqkv, dc_rot, dd_forg,
            qkv_part.stride(0), qkv_part.stride(1), dqkv.stride(0), dqkv.stride(1),
            T=T, H_KV=h_kv, G=G, scale_q=Q_SCALE_124_TO_128, z_scale=Z_SCALE_128,
            BLOCK_T=BLOCK_T,
        )
        return dqkv, dc_rot.to(c_rot_f32.dtype), dd_forg.to(c_rot_f32.dtype)
    B, T, _ = qkv_part.shape
    G = h_q // h_kv
    q_raw, k_raw, v_raw = qkv_part.split([124 * h_q, 124 * h_kv, 128 * h_kv], dim=-1)
    q_c = q_raw.view(B, T, h_q, 62, 2).permute(0, 2, 1, 3, 4).float()
    k_c = k_raw.view(B, T, h_kv, 62, 2).permute(0, 2, 1, 3, 4).float()
    v_c = v_raw.view(B, T, h_kv, 64, 2).permute(0, 2, 1, 3, 4).float()
    phi_64 = c_rot_f32.unsqueeze(-1) * inv_freq_f32.view(1, 1, 1, 64)
    cos_kv, sin_kv = torch.cos(phi_64), torch.sin(phi_64)
    cos_q, sin_q = cos_kv[:, :, :, :62].repeat_interleave(G, dim=1), sin_kv[:, :, :, :62].repeat_interleave(G, dim=1)
    dq_rot = dq[:, :, :, :124].view(B, h_q, T, 62, 2).float()
    dk_rot = dk[:, :, :, :124].view(B, h_kv, T, 62, 2).float()
    dv_rot = dv.view(B, h_kv, T, 64, 2).float()

    qy0 = (q_c[..., 0] * cos_q - q_c[..., 1] * sin_q) * Q_SCALE_124_TO_128
    qy1 = (q_c[..., 0] * sin_q + q_c[..., 1] * cos_q) * Q_SCALE_124_TO_128
    dq_in = torch.stack(
        [(dq_rot[..., 0] * cos_q + dq_rot[..., 1] * sin_q) * Q_SCALE_124_TO_128,
         (-dq_rot[..., 0] * sin_q + dq_rot[..., 1] * cos_q) * Q_SCALE_124_TO_128],
        dim=-1,
    ).flatten(-2).transpose(1, 2).reshape(B, T, 124 * h_q)

    ck, sk = cos_kv[:, :, :, :62], sin_kv[:, :, :, :62]
    ky0, ky1 = k_c[..., 0] * ck - k_c[..., 1] * sk, k_c[..., 0] * sk + k_c[..., 1] * ck
    dk_in = torch.stack(
        [dk_rot[..., 0] * ck + dk_rot[..., 1] * sk, -dk_rot[..., 0] * sk + dk_rot[..., 1] * ck], dim=-1
    ).flatten(-2).transpose(1, 2).reshape(B, T, 124 * h_kv)

    vy0, vy1 = v_c[..., 0] * cos_kv + v_c[..., 1] * sin_kv, -v_c[..., 0] * sin_kv + v_c[..., 1] * cos_kv
    dv_in = torch.stack(
        [dv_rot[..., 0] * cos_kv - dv_rot[..., 1] * sin_kv, dv_rot[..., 0] * sin_kv + dv_rot[..., 1] * cos_kv],
        dim=-1,
    ).flatten(-2).transpose(1, 2).reshape(B, T, 128 * h_kv)

    f62 = inv_freq_f32[:62].view(1, 1, 1, 62)
    f64 = inv_freq_f32.view(1, 1, 1, 64)
    dc_rot = (
        ((dq_rot[..., 1] * qy0 - dq_rot[..., 0] * qy1) * f62).sum(dim=-1).view(B, h_kv, G, T).sum(dim=2)
        + ((dk_rot[..., 1] * ky0 - dk_rot[..., 0] * ky1) * f62).sum(dim=-1)
        - ((dv_rot[..., 1] * vy0 - dv_rot[..., 0] * vy1) * f64).sum(dim=-1)
    )
    dz = -dq[:, :, :, 124].float().view(B, h_kv, G, T).sum(dim=2) + dk[:, :, :, 125].float()
    dd_forg = dz * Z_SCALE_128
    dqkv = torch.cat([dq_in, dk_in, dv_in], dim=-1).to(qkv_part.dtype).contiguous()
    return dqkv, dc_rot.to(c_rot_f32.dtype).contiguous(), dd_forg.to(c_rot_f32.dtype).contiguous()


@_audio_decoupled_qkvu_124_4_bwd_op.register_fake
def _(dq, dk, dv, qkv_part, c_rot_f32, inv_freq_f32, h_q, h_kv):
    return (
        torch.empty_like(qkv_part, memory_format=torch.contiguous_format),
        torch.empty_like(c_rot_f32, memory_format=torch.contiguous_format),
        torch.empty_like(c_rot_f32, memory_format=torch.contiguous_format),
    )


def _audio_decoupled_setup_ctx(ctx, inputs, output):
    qkv_part, c_rot_f32, _d_forg_f32, inv_freq_f32, h_q, h_kv, _split_bf16 = inputs
    ctx.save_for_backward(qkv_part, c_rot_f32, inv_freq_f32)
    ctx.h_q, ctx.h_kv = h_q, h_kv


def _audio_decoupled_bwd(ctx, dq, dk, dv):
    qkv_part, c_rot_f32, inv_freq_f32 = ctx.saved_tensors
    dqkv, dc_rot, dd_forg = _audio_decoupled_qkvu_124_4_bwd_op(
        dq, dk, dv, qkv_part, c_rot_f32, inv_freq_f32, ctx.h_q, ctx.h_kv
    )
    return dqkv, dc_rot, dd_forg, None, None, None, None


_audio_decoupled_qkvu_124_4_fwd_op.register_autograd(_audio_decoupled_bwd, setup_context=_audio_decoupled_setup_ctx)


# ---------------------------------------------------------------------------
# 3. Attention Modules for All 5 Pre-Registered Audio Codec Arms
# ---------------------------------------------------------------------------


class StandardAudioRoPEGQA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, rope_base: float = 10_000.0) -> None:
        super().__init__()
        assert d_model // n_heads == 128 and n_heads % n_kv_heads == 0
        self.d_model, self.n_heads, self.n_kv_heads = d_model, n_heads, n_kv_heads
        self.qkv = nn.Linear(d_model, 128 * (n_heads + 2 * n_kv_heads), bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        ret = super()._apply(*args, **kwargs)
        self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        return ret

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        q, k, v = _audio_std_rope_128_fwd_op(self.qkv(x), self.inv_freq.float(), self.n_heads, self.n_kv_heads)
        out = _gqa_sdpa(q, k, v, is_causal=True)
        diag: Optional[Dict[str, torch.Tensor]] = None
        if return_diagnostics:
            pos = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, 1, T).expand(B, self.n_kv_heads, T)
            diag = {"g": torch.ones_like(pos), "clock": pos}
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D)), diag


class CausalCDRoPEGQA(nn.Module):
    """Causal Convolutional Dynamic RoPE (`arXiv:2612.00675` adapted cleanly to autoregressive GQA).

    Applies a strictly causal left-padded depthwise 1D convolution (`kernel_size = 7`, ~560 ms at
    12.5 Hz) + SiLU + pointwise projection to predict a per-KV-group dynamic temporal shift
    `Δt_{t,k} = softplus(shift_scale_k) * tanh(raw_{t,k})` added to chronological index `t`:
    `p_{t,k} = t + Δt_{t,k}`. Initialized at `Δt == 0` so step-0 matches standard RoPE cleanly.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        rope_base: float = 10_000.0,
        kernel_size: int = 7,
        init_shift_scale: float = 2.0,
    ) -> None:
        super().__init__()
        assert d_model // n_heads == 128 and n_heads % n_kv_heads == 0
        self.d_model, self.n_heads, self.n_kv_heads = d_model, n_heads, n_kv_heads
        self.group_size = n_heads // n_kv_heads
        self.kernel_size = kernel_size

        self.qkv = nn.Linear(d_model, 128 * (n_heads + 2 * n_kv_heads), bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Depthwise-separable causal 1D conv predicting dynamic RoPE shift Δt
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=False)
        self.shift_proj = nn.Linear(d_model, n_kv_heads, bias=True)
        nn.init.zeros_(self.shift_proj.weight)
        nn.init.zeros_(self.shift_proj.bias)
        self.shift_scale_raw = nn.Parameter(torch.full((n_kv_heads,), math.log(math.expm1(init_shift_scale)), dtype=torch.float32))

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        ret = super()._apply(*args, **kwargs)
        self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        return ret

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        # Strictly causal left-padded depthwise conv: depends ONLY on x[:, max(0, t-k+1) : t+1]
        x_pad = F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0))  # (B, D, T + k - 1)
        conv_h = F.silu(self.dw_conv(x_pad)).transpose(1, 2)  # (B, T, D)
        raw_dt = self.shift_proj(conv_h).transpose(1, 2).float()  # (B, H_kv, T)
        scale = F.softplus(self.shift_scale_raw.float()).view(1, self.n_kv_heads, 1)
        delta_t = scale * torch.tanh(raw_dt)  # (B, H_kv, T)

        base_pos = torch.arange(T, device=x.device, dtype=torch.float32).view(1, 1, T)
        dyn_pos = base_pos + delta_t  # (B, H_kv, T) fp32

        phi = dyn_pos.unsqueeze(-1) * self.inv_freq.float().view(1, 1, 1, 64)
        cos_kv, sin_kv = torch.cos(phi), torch.sin(phi)
        cos_q = cos_kv.repeat_interleave(self.group_size, dim=1)
        sin_q = sin_kv.repeat_interleave(self.group_size, dim=1)

        q_r, k_r, v_r = self.qkv(x).split([128 * self.n_heads, 128 * self.n_kv_heads, 128 * self.n_kv_heads], dim=-1)
        qf = q_r.view(B, T, self.n_heads, 64, 2).permute(0, 2, 1, 3, 4).float()
        kf = k_r.view(B, T, self.n_kv_heads, 64, 2).permute(0, 2, 1, 3, 4).float()
        q_rot = torch.stack([qf[..., 0] * cos_q - qf[..., 1] * sin_q, qf[..., 0] * sin_q + qf[..., 1] * cos_q], dim=-1).flatten(-2).to(x.dtype)
        k_rot = torch.stack([kf[..., 0] * cos_kv - kf[..., 1] * sin_kv, kf[..., 0] * sin_kv + kf[..., 1] * cos_kv], dim=-1).flatten(-2).to(x.dtype)
        v = v_r.view(B, T, self.n_kv_heads, 128).transpose(1, 2)

        out = _gqa_sdpa(q_rot, k_rot, v, is_causal=True)
        diag: Optional[Dict[str, torch.Tensor]] = None
        if return_diagnostics:
            # Effective local increment for logging (clock = dyn_pos + 1 so non-zero at t=0)
            clk = dyn_pos + 1.0
            g_eff = torch.cat([clk[:, :, :1], clk[:, :, 1:] - clk[:, :, :-1]], dim=-1)
            diag = {"g": g_eff.detach(), "clock": clk.detach(), "delta_t_std": delta_t.std().detach()}
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D)), diag


class HelicalAudioGQA(nn.Module):
    """14-bit Dekker GQA (`124+4 = 128`) supporting `ema`, `linear`, `fox`, and `decoupled` clocks."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_gate: int = 32,
        rope_base: float = 10_000.0,
        clock_mode: str = "ema",
        use_deadzone: bool = False,
        init_deadzone: float = 0.06,
        n_zero_floor_groups: int = 1,
        n_nope_vault_groups: int = 0,
        max_gamma: float = 0.95,
        max_eps: float = 1.0,
        init_ruler_eps: float = 0.85,
        eps_init_override: Optional[Tuple[float, ...]] = None,
        lambda_init_override: Optional[Tuple[float, ...]] = None,
        linear_bias_init: Optional[Tuple[float, ...]] = None,
        split_bf16: bool = True,
    ) -> None:
        super().__init__()
        assert d_model // n_heads == 128 and n_heads % n_kv_heads == 0
        assert clock_mode in ("ema", "linear", "fox", "decoupled")
        self.d_model, self.n_heads, self.n_kv_heads = d_model, n_heads, n_kv_heads
        self.group_size = n_heads // n_kv_heads
        self.d_gate = d_gate
        self.clock_mode = clock_mode
        self.use_deadzone = bool(use_deadzone and clock_mode in ("ema", "decoupled"))
        self.n_nope_vault = (
            min(max(0, n_nope_vault_groups), max(0, n_kv_heads - 1))
            if clock_mode in ("ema", "linear")
            else 0
        )
        self.n_active_clock = n_kv_heads - self.n_nope_vault
        self.n_zero_floor = (
            min(n_zero_floor_groups, self.n_active_clock)
            if clock_mode in ("ema", "decoupled")
            else 0
        )
        self.max_gamma = max_gamma
        self.max_eps = max_eps
        self.split_bf16 = split_bf16
        self.vault_mscale: bool = False
        self.vault_orig_max_len: int = 1024
        self.vault_mscale_beta: float = 0.1
        self.vault_mscale_power: float = 1.0

        self.qkv_dim = 124 * n_heads + 124 * n_kv_heads + 128 * n_kv_heads
        if clock_mode == "fox":
            self.u_dim = n_kv_heads
            self.u_ema_dim = 0
            self.u_forget_dim = n_kv_heads
        elif clock_mode == "linear":
            self.u_dim = self.n_active_clock
            self.u_ema_dim = 0
            self.u_forget_dim = self.n_active_clock
        elif clock_mode == "decoupled":
            self.u_ema_dim = n_kv_heads * d_gate
            # Strictly 0 dead weights: vault group(s) use EMA-protected f_0 = lam_0 * g_ema_0,
            # while non-vault groups use unbounded linear forget gates.
            self.u_forget_dim = max(0, n_kv_heads - self.n_zero_floor)
            self.u_dim = self.u_ema_dim + self.u_forget_dim
        else:
            self.u_ema_dim = self.n_active_clock * d_gate
            self.u_forget_dim = 0
            self.u_dim = self.u_ema_dim
        self.qkvu = nn.Linear(d_model, self.qkv_dim + self.u_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        def _interp_tuple(vals: Tuple[float, ...], target_len: int) -> torch.Tensor:
            if len(vals) == target_len:
                return torch.tensor(vals, dtype=torch.float32)
            if target_len == 1:
                return torch.tensor([vals[0]], dtype=torch.float32)
            idx = torch.linspace(0, len(vals) - 1, steps=target_len)
            lo = idx.floor().long()
            hi = idx.ceil().long()
            w = idx - lo.float()
            base_t = torch.tensor(vals, dtype=torch.float32)
            return base_t[lo] * (1.0 - w) + base_t[hi] * w

        self.gate_bias: Optional[nn.Parameter] = None
        self.gamma_logit: Optional[nn.Parameter] = None
        self.alpha: Optional[nn.Parameter] = None
        self.deadzone_beta: Optional[nn.Parameter] = None
        self.eps_logit: Optional[nn.Parameter] = None
        self.spiral_eta: Optional[nn.Parameter] = None
        self.vault_eta: Optional[nn.Parameter] = None

        n_clk = self.n_active_clock
        if clock_mode == "fox":
            init_f = torch.logspace(math.log10(0.005), math.log10(0.05), steps=n_kv_heads, dtype=torch.float32)
            self.gate_bias = nn.Parameter(-torch.log(torch.expm1(init_f)))
            self.register_buffer("ones_lambda", torch.ones(n_kv_heads, dtype=torch.float32), persistent=False)
        elif clock_mode == "linear":
            b_vals = linear_bias_init if linear_bias_init is not None else (-4.5, -2.0, -0.5, 1.0)
            self.gate_bias = nn.Parameter(_interp_tuple(b_vals, n_clk))
            if lambda_init_override is not None:
                init_lams = _interp_tuple(lambda_init_override, n_clk)
            else:
                init_lams = (
                    torch.logspace(math.log10(5e-4), math.log10(3e-2), steps=n_clk, dtype=torch.float32)
                    if n_clk > 1
                    else torch.tensor([5e-4], dtype=torch.float32)
                )
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))
        else:
            # Both "ema" and "decoupled" share relational cosine-EMA rotary odometer parameters
            init_g = torch.linspace(0.35, 0.90, steps=n_clk, dtype=torch.float32) if n_clk > 1 else torch.tensor([0.65])
            scaled_g = (init_g / max_gamma).clamp(1e-3, 1.0 - 1e-3)
            self.gamma_logit = nn.Parameter(torch.log(scaled_g / (1.0 - scaled_g)))

            target_kappa = math.atanh(0.65) / 0.50
            self.alpha = nn.Parameter(torch.full((n_clk,), math.log(math.exp(target_kappa) - 1.0), dtype=torch.float32))

            if self.use_deadzone:
                self.deadzone_beta = nn.Parameter(
                    torch.full((n_clk,), math.log(math.expm1(max(1e-4, init_deadzone))), dtype=torch.float32)
                )

            n_active_eps = n_clk - self.n_zero_floor
            if n_active_eps > 0:
                if eps_init_override is not None:
                    eps_init = _interp_tuple(eps_init_override, n_active_eps).clamp(1e-3, 0.98)
                else:
                    eps_init = torch.full((n_active_eps,), 0.05, dtype=torch.float32)
                    if n_active_eps >= 2:
                        eps_init[-1] = min(0.98, max(0.05, init_ruler_eps))
                self.eps_logit = nn.Parameter(torch.log(eps_init / (1.0 - eps_init)))

            if clock_mode == "decoupled":
                # Vault group(s): EMA-protected gentle decay lam_0 = 5e-4; non-vault: FoX-style unbounded linear barriers
                if self.n_zero_floor > 0:
                    v_lams = torch.full((self.n_zero_floor,), 5e-4, dtype=torch.float32)
                    self.vault_eta = nn.Parameter(torch.log(torch.expm1(v_lams)))
                if self.u_forget_dim > 0:
                    f_vals = lambda_init_override[self.n_zero_floor :] if (lambda_init_override is not None and len(lambda_init_override) > self.n_zero_floor) else (0.015, 0.10, 0.60)
                    init_f_lin = _interp_tuple(f_vals, self.u_forget_dim).clamp(min=1e-4)
                    self.gate_bias = nn.Parameter(-torch.log(torch.expm1(init_f_lin)))
            else:
                if lambda_init_override is not None:
                    init_lams = _interp_tuple(lambda_init_override, n_clk)
                else:
                    init_lams = (
                        torch.logspace(math.log10(5e-4), math.log10(3e-2), steps=n_clk, dtype=torch.float32)
                        if n_clk > 1
                        else torch.tensor([5e-4], dtype=torch.float32)
                    )
                    if self.n_zero_floor > 0:
                        init_lams[: self.n_zero_floor] = 5e-4
                self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        ret = super()._apply(*args, **kwargs)
        self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        if hasattr(self, "ones_lambda") and self.ones_lambda is not None:
            self.ones_lambda = self.ones_lambda.to(dtype=torch.float32)
        return ret

    def get_lambdas(self) -> torch.Tensor:
        if self.clock_mode == "fox":
            return self.ones_lambda.float()
        if self.clock_mode == "decoupled":
            parts = []
            if self.vault_eta is not None:
                parts.append(F.softplus(self.vault_eta.float()))
            if self.u_forget_dim > 0:
                parts.append(torch.ones(self.u_forget_dim, device=self.qkvu.weight.device, dtype=torch.float32))
            return torch.cat(parts, dim=0)
        assert self.spiral_eta is not None
        lams = F.softplus(self.spiral_eta.float())
        if self.n_nope_vault > 0:
            return torch.cat([torch.zeros(self.n_nope_vault, device=lams.device, dtype=torch.float32), lams], dim=0)
        return lams

    def get_epsilons(self) -> torch.Tensor:
        if self.clock_mode in ("fox", "linear"):
            return torch.zeros(self.n_kv_heads, device=self.qkvu.weight.device, dtype=torch.float32)
        if self.n_zero_floor == self.n_active_clock:
            return torch.zeros(self.n_kv_heads, device=self.qkvu.weight.device, dtype=torch.float32)
        assert self.eps_logit is not None
        act = self.max_eps * torch.sigmoid(self.eps_logit.float())
        prefix_zeros = self.n_nope_vault + self.n_zero_floor
        if prefix_zeros == 0:
            return act
        return torch.cat([torch.zeros(prefix_zeros, device=act.device, dtype=torch.float32), act], dim=0)

    def get_deadzones(self) -> Optional[torch.Tensor]:
        if self.deadzone_beta is None:
            return None
        return F.softplus(self.deadzone_beta.float())

    def set_vault_mscale(
        self,
        enabled: bool = True,
        orig_max_len: int = 1024,
        beta: float = 0.1,
        power: float = 1.0,
    ) -> None:
        """Toggle causal inference-time query scaling on NoPE vault group (`power=1.0` Llama-4 unsquared default; `power=2.0` YaRN-squared)."""
        if int(orig_max_len) < 1:
            raise ValueError(f"orig_max_len must be >= 1, got {orig_max_len}")
        if float(power) <= 0.0:
            raise ValueError(f"power must be > 0, got {power}")
        self.vault_mscale = bool(enabled)
        self.vault_orig_max_len = int(orig_max_len)
        self.vault_mscale_beta = float(beta)
        self.vault_mscale_power = float(power)

    def _compute_ema_g(self, u_ema_raw: torch.Tensor) -> torch.Tensor:
        B, T, _ = u_ema_raw.shape
        Hk_act = self.n_active_clock
        u = u_ema_raw.view(B, T, Hk_act, self.d_gate).transpose(1, 2)
        u_f = F.normalize(u.float(), p=2.0, dim=-1, eps=1e-8)
        assert self.gamma_logit is not None and self.alpha is not None
        gammas = self.max_gamma * torch.sigmoid(self.gamma_logit.float())
        use_tc = u_ema_raw.is_cuda and (u_ema_raw.dtype == torch.bfloat16 or torch.is_autocast_enabled())
        s_prev, _ = chunked_audio_ema_prev_scan(u_f, gammas, use_bf16_tc=use_tc)

        s_norm = s_prev * torch.rsqrt(s_prev.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        novelty = (1.0 - (u_f * s_norm).sum(dim=-1)).clamp(min=0.0, max=2.0)

        if self.deadzone_beta is not None:
            tau = F.softplus(self.deadzone_beta.float()).view(1, Hk_act, 1)
            eff_nu = F.relu(novelty - tau)
        else:
            eff_nu = novelty

        kappas = F.softplus(self.alpha.float()).view(1, Hk_act, 1)
        g_raw = torch.tanh(kappas * eff_nu)
        eps_all = self.get_epsilons()
        eps_act = eps_all[self.n_nope_vault :].view(1, Hk_act, 1)
        g_act = eps_act + (1.0 - eps_act) * g_raw
        if self.n_nope_vault > 0:
            z_nope = torch.zeros((B, self.n_nope_vault, T), device=g_act.device, dtype=torch.float32)
            return torch.cat([z_nope, g_act], dim=1)
        return g_act

    def _compute_clock(self, u_raw: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = u_raw.shape
        Hk = self.n_kv_heads
        if self.clock_mode == "fox":
            assert self.gate_bias is not None
            logits = u_raw.transpose(1, 2).float() + self.gate_bias.float().view(1, Hk, 1)
            return F.softplus(-logits), None
        if self.clock_mode == "linear":
            assert self.gate_bias is not None
            logits = u_raw.transpose(1, 2).float() + self.gate_bias.float().view(1, self.n_active_clock, 1)
            g_act = torch.sigmoid(logits)
            if self.n_nope_vault > 0:
                z_nope = torch.zeros((B, self.n_nope_vault, T), device=g_act.device, dtype=torch.float32)
                return torch.cat([z_nope, g_act], dim=1), None
            return g_act, None
        if self.clock_mode == "decoupled":
            u_ema, u_forg = u_raw.split([self.u_ema_dim, self.u_forget_dim], dim=-1)
            g_ema = self._compute_ema_g(u_ema)  # (B, Hk, T)
            f_parts: List[torch.Tensor] = []
            if self.n_zero_floor > 0:
                assert self.vault_eta is not None
                v_lam = F.softplus(self.vault_eta.float()).view(1, self.n_zero_floor, 1)
                f_parts.append(v_lam * g_ema[:, : self.n_zero_floor, :])
            if self.u_forget_dim > 0:
                assert self.gate_bias is not None
                f_logits = u_forg.transpose(1, 2).float() + self.gate_bias.float().view(1, self.u_forget_dim, 1)
                f_parts.append(F.softplus(-f_logits))
            f_barrier = torch.cat(f_parts, dim=1)  # (B, Hk, T)
            return g_ema, f_barrier
        return self._compute_ema_g(u_raw), None

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if self.split_bf16 and x.dtype == torch.float16:
            raise ValueError("Dekker 124+4 helical coordinates require bf16 or fp32.")
        B, T, _ = x.shape
        qkvu = self.qkvu(x)
        qkv_part, u_raw = qkvu.split([self.qkv_dim, self.u_dim], dim=-1)

        g, f_barrier = self._compute_clock(u_raw)  # (B, H_kv, T) fp32
        clock = torch.cumsum(g, dim=-1)
        lambdas = self.get_lambdas()
        is_rotary = self.clock_mode != "fox"
        eff_split = bool(self.split_bf16 and qkv_part.dtype == torch.bfloat16)

        if self.clock_mode == "decoupled":
            assert f_barrier is not None
            d_forget = torch.cumsum(f_barrier, dim=-1)
            q_128, k_128, v_128 = _audio_decoupled_qkvu_124_4_fwd_op(
                qkv_part, clock, d_forget, self.inv_freq.float(), self.n_heads, self.n_kv_heads, eff_split
            )
        else:
            d_forget = None
            q_128, k_128, v_128 = _audio_qkvu_124_4_fwd_op(
                qkv_part, clock, lambdas, self.inv_freq.float(), self.n_heads, self.n_kv_heads, eff_split, is_rotary
            )
        if self.vault_mscale and self.n_nope_vault > 0 and T > self.vault_orig_max_len:
            pos = torch.arange(1, T + 1, device=q_128.device, dtype=torch.float32).view(1, 1, T, 1)
            q_temp = (1.0 + self.vault_mscale_beta * torch.log((pos / float(self.vault_orig_max_len)).clamp(min=1.0))).pow(
                self.vault_mscale_power
            )
            v_heads = self.n_nope_vault * self.group_size
            q_128 = q_128.clone()
            q_128[:, :v_heads, :, :124] = (q_128[:, :v_heads, :, :124].float() * q_temp).to(q_128.dtype)
        attn_out = _gqa_sdpa(q_128, k_128, v_128, is_causal=True)
        if is_rotary:
            out_btd = _audio_out_rotary_128_fwd_op(attn_out, clock, self.inv_freq.float())
        else:
            out_btd = attn_out.transpose(1, 2).contiguous().view(B, T, self.d_model)

        diag: Optional[Dict[str, torch.Tensor]] = None
        if return_diagnostics:
            diag = {
                "g": g.detach(),
                "clock": clock.detach(),
                "eps": self.get_epsilons().detach(),
                "lambdas": lambdas.detach(),
            }
            if f_barrier is not None and d_forget is not None:
                diag["g_forget"] = f_barrier.detach()
                diag["clock_forget"] = d_forget.detach()
            dz = self.get_deadzones()
            if dz is not None:
                diag["deadzones"] = dz.detach()
        return self.o_proj(out_btd), diag


# ---------------------------------------------------------------------------
# 4. Full 124M Parameter-Matched Audio Codec SwiGLU Transformer
# ---------------------------------------------------------------------------


class AudioRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def _build_audio_layer_attn(
    arm: str,
    layer_idx: int,
    d_model: int,
    n_heads: int,
    n_kv_heads: int,
    d_gate: int,
    rope_base: float,
) -> nn.Module:
    if arm == "standard_rope":
        return StandardAudioRoPEGQA(d_model, n_heads, n_kv_heads, rope_base=rope_base)
    if arm == "cd_rope_causal":
        return CausalCDRoPEGQA(d_model, n_heads, n_kv_heads, rope_base=rope_base)
    if arm == "fox_dekker_scalar":
        return HelicalAudioGQA(d_model, n_heads, n_kv_heads, d_gate=d_gate, rope_base=rope_base, clock_mode="fox")
    if arm == "helical_gqa_v21":
        return HelicalAudioGQA(
            d_model, n_heads, n_kv_heads, d_gate=d_gate, rope_base=rope_base, clock_mode="ema", use_deadzone=False
        )
    if arm == "helical_gqa_v21_deadzone":
        return HelicalAudioGQA(
            d_model, n_heads, n_kv_heads, d_gate=d_gate, rope_base=rope_base, clock_mode="ema", use_deadzone=True, init_deadzone=0.06
        )
    if arm == "split_ema2_linear_audio":
        audio_lams = (0.0005, 0.015, 0.10, 0.60)
        if layer_idx < 2:
            return HelicalAudioGQA(
                d_model, n_heads, n_kv_heads, d_gate=d_gate, rope_base=rope_base,
                clock_mode="ema", use_deadzone=False, n_zero_floor_groups=1,
                eps_init_override=(0.02, 0.05, 0.10), lambda_init_override=audio_lams,
            )
        return HelicalAudioGQA(
            d_model, n_heads, n_kv_heads, d_gate=d_gate, rope_base=rope_base,
            clock_mode="linear", linear_bias_init=(-4.5, -2.0, -0.5, 1.0), lambda_init_override=audio_lams,
        )
    if arm == "decoupled_ema_rot_linear_forget":
        return HelicalAudioGQA(
            d_model, n_heads, n_kv_heads, d_gate=d_gate, rope_base=rope_base,
            clock_mode="decoupled", use_deadzone=False, n_zero_floor_groups=1,
            eps_init_override=(0.02, 0.05, 0.10), lambda_init_override=(0.0005, 0.015, 0.10, 0.60),
        )
    if arm == "split_ema2_nope_vault_audio":
        audio_lams_3 = (0.015, 0.10, 0.60)
        if layer_idx < 2:
            return HelicalAudioGQA(
                d_model, n_heads, n_kv_heads, d_gate=d_gate, rope_base=rope_base,
                clock_mode="ema", use_deadzone=False, n_zero_floor_groups=0, n_nope_vault_groups=1,
                eps_init_override=(0.02, 0.05, 0.10), lambda_init_override=audio_lams_3,
            )
        return HelicalAudioGQA(
            d_model, n_heads, n_kv_heads, d_gate=d_gate, rope_base=rope_base,
            clock_mode="linear", n_nope_vault_groups=1,
            linear_bias_init=(-2.0, -0.5, 1.0), lambda_init_override=audio_lams_3,
        )
    raise ValueError(f"Unknown audio arm: {arm!r}. Expected one of {VALID_AUDIO_ARMS}")


class AudioSwiGLUBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        arm: str,
        layer_idx: int,
        d_gate: int,
        rope_base: float,
    ) -> None:
        super().__init__()
        self.norm1 = AudioRMSNorm(d_model)
        self.attn = _build_audio_layer_attn(arm, layer_idx, d_model, n_heads, n_kv_heads, d_gate, rope_base)
        self.norm2 = AudioRMSNorm(d_model)
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        a_out, diag = self.attn(self.norm1(x), return_diagnostics=return_diagnostics)
        x = x + a_out
        gu = self.gate_up(self.norm2(x))
        g_part, u_part = gu.chunk(2, dim=-1)
        x = x + self.down(F.silu(g_part) * u_part)
        return x, diag


@dataclass
class AudioCodecLMConfig:
    """Default 124.8M GQA Audio Codec LM for Mimi RVQ-0 (`vocab_size = 2064`, `d_head = 128`)."""

    vocab_size: int = 2064
    d_model: int = 1024
    n_heads: int = 8
    n_kv_heads: int = 4
    n_layers: int = 12
    base_d_ff: int = 2304
    d_gate: int = 32
    rope_base: float = 10_000.0
    param_match: bool = True


def compute_audio_matched_layer_dffs(cfg: AudioCodecLMConfig, arm: str, align: int = 16) -> List[int]:
    """Compute TensorCore-aligned (`mod 16`) per-layer SwiGLU `d_ff` matching `standard_rope` within `< 0.05%`."""
    n_layers = max(1, cfg.n_layers)
    if not cfg.param_match or arm == "standard_rope":
        return [cfg.base_d_ff] * n_layers
    p_std = sum(
        p.numel()
        for p in _build_audio_layer_attn(
            "standard_rope", 0, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_gate, cfg.rope_base
        ).parameters()
    )
    total_diff = 0
    for li in range(n_layers):
        p_arm = sum(
            p.numel()
            for p in _build_audio_layer_attn(
                arm, li, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_gate, cfg.rope_base
            ).parameters()
        )
        total_diff += p_arm - p_std
    eff_align = align if (align > 1 and cfg.base_d_ff % align == 0) else 1
    target_total_ff = (n_layers * cfg.base_d_ff) - (total_diff / (3.0 * cfg.d_model))
    total_blocks = max(n_layers * max(1, 64 // eff_align), round(target_total_ff / float(eff_align)))
    q, r = divmod(total_blocks, n_layers)
    return [(q + 1) * eff_align if li < r else q * eff_align for li in range(n_layers)]


class AudioCodecTransformer(nn.Module):
    def __init__(self, cfg: AudioCodecLMConfig, arm: str = "helical_gqa_v21_deadzone") -> None:
        super().__init__()
        if arm not in VALID_AUDIO_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; valid={VALID_AUDIO_ARMS}")
        self.cfg = cfg
        self.arm = arm
        self.layer_dffs = compute_audio_matched_layer_dffs(cfg, arm)
        self.d_ff = round(sum(self.layer_dffs) / len(self.layer_dffs))

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                AudioSwiGLUBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    d_ff=self.layer_dffs[li],
                    arm=arm,
                    layer_idx=li,
                    d_gate=cfg.d_gate,
                    rope_base=cfg.rope_base,
                )
                for li in range(cfg.n_layers)
            ]
        )
        self.final_norm = AudioRMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        res_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for blk in self.blocks:
            if isinstance(blk.attn, HelicalAudioGQA):
                nn.init.normal_(blk.attn.qkvu.weight, mean=0.0, std=std)
            else:
                nn.init.normal_(blk.attn.qkv.weight, mean=0.0, std=std)
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.gate_up.weight, mean=0.0, std=std)
            nn.init.normal_(blk.down.weight, mean=0.0, std=res_std)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_vault_mscale(
        self,
        enabled: bool = True,
        orig_max_len: int = 1024,
        beta: float = 0.1,
        power: float = 1.0,
    ) -> None:
        for blk in self.blocks:
            if isinstance(blk.attn, HelicalAudioGQA):
                blk.attn.set_vault_mscale(enabled=enabled, orig_max_len=orig_max_len, beta=beta, power=power)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, torch.Tensor]]]]:
        x = self.tok_emb(idx)
        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_diagnostics else None
        for blk in self.blocks:
            x, d = blk(x, return_diagnostics=return_diagnostics)
            if diags is not None and d is not None:
                diags.append(d)
        x = self.final_norm(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            return logits, loss, diags
        return self.lm_head(x[:, -1:, :]), None, diags


AUDIO_CLOCK_PARAM_NAMES = (
    "gamma_logit",
    "alpha",
    "deadzone_beta",
    "eps_logit",
    "gate_bias",
    "spiral_eta",
    "vault_eta",
    "dw_conv",
    "shift_proj",
    "shift_scale_raw",
)


def freeze_audio_clock_parameters(model: AudioCodecTransformer) -> Dict[str, Any]:
    """Freeze 100% of positional/clock/conv parameters with bitwise 0.0 drift under decoupled AdamW."""
    frozen = 0
    trainable = 0
    for name, p in model.named_parameters():
        if any(k in name for k in AUDIO_CLOCK_PARAM_NAMES):
            p.requires_grad_(False)
            frozen += p.numel()
        else:
            p.requires_grad_(True)
            trainable += p.numel()

    frozen_slices: List[Tuple[nn.Parameter, int, torch.Tensor]] = []
    hook_handles: List[Any] = []
    for blk in model.blocks:
        if isinstance(blk.attn, HelicalAudioGQA):
            qkv_dim = blk.attn.qkv_dim
            u_dim = blk.attn.u_dim
            frozen += u_dim * blk.attn.d_model
            trainable -= u_dim * blk.attn.d_model
            u_snap = blk.attn.qkvu.weight.detach()[qkv_dim:, :].clone()
            frozen_slices.append((blk.attn.qkvu.weight, qkv_dim, u_snap))

            def _zero_u_rows(grad: torch.Tensor, qd: int = qkv_dim) -> torch.Tensor:
                g = grad.clone()
                g[qd:, :] = 0.0
                return g

            hook_handles.append(blk.attn.qkvu.weight.register_hook(_zero_u_rows))

            def _restore_pre_fwd(mod: nn.Module, _inp: Any, qd: int = qkv_dim, snap: torch.Tensor = u_snap) -> None:
                with torch.no_grad():
                    mod.qkvu.weight.data[qd:, :].copy_(snap.to(device=mod.qkvu.weight.device, dtype=mod.qkvu.weight.dtype))

            hook_handles.append(blk.attn.register_forward_pre_hook(_restore_pre_fwd))

    opt_handle: Optional[Any] = None
    if frozen_slices:
        param_ids = {id(w) for w, _, _ in frozen_slices}

        def _post_step(opt: torch.optim.Optimizer, _args: Any, _kwargs: Any) -> None:
            opt_pids = {id(p) for pg in opt.param_groups for p in pg["params"]}
            if not (param_ids & opt_pids):
                return
            with torch.no_grad():
                for w, qd, snap in frozen_slices:
                    if id(w) in opt_pids:
                        w.data[qd:, :].copy_(snap.to(device=w.device, dtype=w.dtype))

        opt_handle = register_optimizer_step_post_hook(_post_step)

    return {
        "frozen_clock_params": frozen,
        "trainable_backbone_params": trainable,
        "hook_handles": hook_handles,
        "opt_handle": opt_handle,
    }
