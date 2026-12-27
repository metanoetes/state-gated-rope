"""v2.1 Production Grouped-Query Attention (`d_head = 128`) Helical State-Gated RoPE (`1.3B–70B` Scale).

Implements all five scaling upgrades identified across the `124M` 23-run (`11.5B`-token) & 12-architecture `16k` audit:
1. **GQA KV-Group Clock Sharing + Single Fused `W_qkvu` GEMM (`< 0.3%` total param overhead, `0` dead weights):**
   Each KV group (`G = H_q // H_kv` Query heads sharing `1` K/V head) shares one semantic clock `(S_{t,k}, C_{t,k})`.
   `Q` and `K` project strictly `124` content channels/head (`62` rotary planes), `V` projects all `128` channels/head
   (`64` rotary planes), and `U` projects `d_gate` channels/KV-head inside a single `nn.Linear(d_model, D_qkvu)` GEMM
   (`D_qkvu = 3120` vs. `3072` for standard `1.3B` 16:4 GQA — `+48` rows = `+0.29%` layer parameters).
2. **Role-Split KV-Group Floor (`eps_0 == 0.0` Hard-Zero Retrieval Wire + Uncapped `max_eps = 1.0` Syntactic Ruler):**
   Reserves `n_zero_floor_groups` (default `1` of `4` KV groups, `hk = 0`) with an identically zero floor (`eps_0 == 0.0`)
   and ultra-gentle decay (`lambda_0 = 5e-4`) so it acts as a pure-novelty / near-NoPE long-horizon memory wire across
   `16k–64k` tokens without leaking unconditional floor ticks, while uncapping `max_eps = 1.0` on `hk >= 1` (`init_eps = 0.85`
   on the dedicated syntactic ruler group `hk = H_kv - 1`) for uniform mid-sequence indentation and digit counting.
3. **14-Bit Dekker Double-`bf16` Helical Split (`124 + 4 = 128` Inside Unmodified FlashAttention-3):**
   Splits `z = (lambda_k * C_{t,k}) * (sqrt(128) / s)` into `(z_hi, z_lo)` across channels `124..127` with exact `bf16`
   anchor `s = 4.0`, bounding helical staircase error by `|Δ logit| <= 2^-15 * lambda_k * C_T` (`0.019` nats measured at
   `T = 65,536`; shift-invariant `z_t <- z_t - z_anchor` rebasing extends arbitrarily to `128k–1M`) inside 100% unmodified
   `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)` execution (`bf16` / `fp32`; not `fp16`).
4. **Single-Kernel `@triton.jit` `T = 1` Decode (`_gqa_decode_step_124_4_kernel`, `CUDAGraph`-Native):**
   Fuses `u` L2-normalization, EMA recurrence update (or 1-float linear clock), role-split floor-gated clock increment,
   SFU `cos/sin`, 14-bit Dekker split, multi-head `Q` rotation, and in-place `(K, V)` cache writes into one Triton launch.
5. **Split-Depth Linear-Clock GQA (`split_ema2_linear_gqa`: `L0–L1` EMA + `L2+` 1-Float Linear Clock `sigmoid(w_k^T x_t + b_k)`):**
   Uses stateful EMA novelty in `L0–L1` to break BOS-free homogeneous prefix / indentation symmetry before contextualization,
   and 1-float linear GQA clocks (`clock_mode="linear"`, zero EMA state) in `L2..L_{N-1}`, cutting recurrent KV state `9.0x` at `24L`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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

S_BF16_ANCHOR = 4.0  # Exact power-of-two in bf16
Z_SCALE_128 = math.sqrt(128.0) / S_BF16_ANCHOR  # 2 * sqrt(2) = 2.8284271247461903
Q_SCALE_124_TO_128 = math.sqrt(128.0 / 124.0)


def _gqa_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if HAS_SDPA_GQA:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True)
    g = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(
        q,
        k.repeat_interleave(g, dim=1),
        v.repeat_interleave(g, dim=1),
        attn_mask=attn_mask,
        is_causal=is_causal,
    )


def _validate_kv_cache_bounds(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    batch_size: int,
    seq_len: int,
    start_pos: int,
    pos_tensor: Optional[torch.Tensor],
    fixed_kv_len: Optional[int],
) -> int:
    """Validate host-known KV-cache dimensions and slot bounds with zero GPU synchronization."""
    max_cache_len = k_cache.shape[2]
    if v_cache.shape[2] != max_cache_len:
        raise ValueError(
            f"k_cache max_seq_len ({max_cache_len}) must match v_cache max_seq_len ({v_cache.shape[2]})"
        )
    if pos_tensor is not None:
        if seq_len != 1:
            raise ValueError(f"pos_tensor is only supported for T == 1 decode, got T={seq_len}")
        if pos_tensor.is_floating_point() or pos_tensor.is_complex() or pos_tensor.dtype == torch.bool:
            raise ValueError(f"pos_tensor must have an integer dtype, got {pos_tensor.dtype}")
        if pos_tensor.numel() not in (1, batch_size):
            raise ValueError(f"pos_tensor must have numel() in {{1, B={batch_size}}}, got {pos_tensor.numel()}")
    else:
        if start_pos < 0 or start_pos + seq_len > max_cache_len:
            raise ValueError(
                f"KV-cache write range [{start_pos}, {start_pos + seq_len}) exceeds max_seq_len={max_cache_len}"
            )
    if fixed_kv_len is not None and not (1 <= fixed_kv_len <= max_cache_len):
        raise ValueError(f"fixed_kv_len={fixed_kv_len} must be in [1, max_seq_len={max_cache_len}]")
    return max_cache_len


def _gqa_kv_decode_sdpa(
    q_128: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    start_pos: int,
    pos_tensor: Optional[torch.Tensor],
    fixed_kv_len: Optional[int],
) -> torch.Tensor:
    """Shared T == 1 KV-cache SDPA windowing & per-batch causal masking for GQA decode.

    Windowing contract (T == 1, max_cache_len = k_cache.shape[2]):
      (pos_tensor, fixed_kv_len)
        ├── fixed_kv_len != None -> [:fixed_kv_len] + mask (arange(fixed_kv_len) <= pos_rhs), 0 host syncs (CUDAGraph-safe)
        ├── pos_tensor != None   -> stream-capture guard + [:max(pos)+1] (mask=None if B==1 or uniform; <=pos_tensor if B>1)
        └── both None            -> [:start_pos + 1] with attn_mask=None (0 host syncs, Flash-Decoding fast path)
    """
    max_cache_len = k_cache.shape[2]
    device = q_128.device
    if fixed_kv_len is not None:
        if pos_tensor is not None:
            p_rhs: Any = pos_tensor.to(device=device).clamp(min=0).view(-1, 1, 1, 1)
        else:
            p_rhs = max(0, start_pos)
        mask_1 = torch.arange(fixed_kv_len, device=device).view(1, 1, 1, fixed_kv_len) <= p_rhs
        return _gqa_sdpa(
            q_128,
            k_cache[:, :, :fixed_kv_len, :],
            v_cache[:, :, :fixed_kv_len, :],
            is_causal=False,
            attn_mask=mask_1,
        )
    if pos_tensor is not None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "CUDA stream capture (CUDAGraph) with pos_tensor requires fixed_kv_len so SDPA window shape stays static."
            )
        p_min = int(pos_tensor.min().item())
        p_max = int(pos_tensor.max().item())
        if p_min < 0 or p_max >= max_cache_len:
            raise ValueError(
                f"pos_tensor values [{p_min}, {p_max}] out of bounds for max_seq_len={max_cache_len}"
            )
        kv_end = p_max + 1
        if pos_tensor.numel() > 1 and p_min != p_max:
            p_rhs = pos_tensor.to(device=device).view(-1, 1, 1, 1)
            mask_1 = torch.arange(kv_end, device=device).view(1, 1, 1, kv_end) <= p_rhs
            return _gqa_sdpa(
                q_128,
                k_cache[:, :, :kv_end, :],
                v_cache[:, :, :kv_end, :],
                is_causal=False,
                attn_mask=mask_1,
            )
        return _gqa_sdpa(q_128, k_cache[:, :, :kv_end, :], v_cache[:, :, :kv_end, :], is_causal=False)
    kv_end = start_pos + 1
    return _gqa_sdpa(q_128, k_cache[:, :, :kv_end, :], v_cache[:, :, :kv_end, :], is_causal=False)


# ---------------------------------------------------------------------------
# 1. Two-Level TensorCore Block-Chunked Causal EMA Scan (O(T) Memory)
# ---------------------------------------------------------------------------

_EMA_CHUNK_CACHE: Dict[Tuple[int, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_chunk_ema_grids(chunk_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (chunk_size, str(device), torch.float32)
    if key not in _EMA_CHUNK_CACHE:
        idx = torch.arange(chunk_size, device=device, dtype=torch.float32)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (C, C): i - j
        end_offset = (chunk_size - 1.0) - idx  # (C,)
        _EMA_CHUNK_CACHE[key] = (idx, diff, end_offset)
    return _EMA_CHUNK_CACHE[key]


def chunked_gqa_ema_prev_scan(
    u: torch.Tensor,
    gammas: torch.Tensor,
    chunk_size: int = 128,
    use_bf16_tc: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute strict causal EMA `S_{t-1}` for `(B, H_kv, T, D_g)` in O(T) memory via two-level chunked GEMMs."""
    B, Hk, T, Dg = u.shape
    device = u.device
    g_f = gammas.float()  # (Hk,)

    if T == 1:
        s_prev = torch.zeros_like(u, dtype=torch.float32)
        last = (1.0 - g_f.view(1, Hk, 1)) * u[:, :, 0, :].float()
        return s_prev, last

    C = min(chunk_size, T)
    n_chunks = (T + C - 1) // C
    T_pad = n_chunks * C
    if T_pad > T:
        u_pad = F.pad(u, (0, 0, 0, T_pad - T))
    else:
        u_pad = u

    u_chunks = u_pad.view(B, Hk, n_chunks, C, Dg)
    idx, diff, end_off = _get_chunk_ema_grids(C, device)
    log_g = torch.log(g_f.clamp(min=1e-7)).view(Hk, 1, 1)
    one_minus_g = (1.0 - g_f).view(Hk, 1, 1)

    # 1. End-of-chunk summaries: sum_{j=0}^{C-1} (1 - gamma) * gamma^{C - 1 - j} u_j
    w_end = (1.0 - g_f).view(Hk, 1) * torch.exp(torch.log(g_f.clamp(min=1e-7)).view(Hk, 1) * end_off.view(1, C))
    if use_bf16_tc and u.is_cuda:
        chunk_ends = torch.einsum("hc,bhncd->bhnd", w_end.to(torch.bfloat16), u_chunks.to(torch.bfloat16)).float()
    else:
        chunk_ends = torch.einsum("hc,bhncd->bhnd", w_end, u_chunks.float())

    # 2. Exact fp32 inter-chunk boundary scan (n_chunks x n_chunks is tiny: 32x32 at T=4096)
    if n_chunks > 1:
        n_idx = torch.arange(n_chunks, device=device, dtype=torch.float32)
        n_diff = n_idx.unsqueeze(1) - n_idx.unsqueeze(0) - 1.0  # (N, N): m - n - 1 >= 0 for m > n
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

    # 3. Strict-lower intra-chunk contribution: for i > j, weight = (1 - gamma) * gamma^{i - 1 - j}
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

    # 4. Carry chunk_init into position i within chunk via gamma^i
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
# 2. Fused Triton Custom Ops for d_head = 128 GQA (124+4 Dekker & T=1 Decode)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _gqa_qkvu_124_4_fwd_kernel(
        QKV_ptr,
        C_ptr,
        LAM_ptr,
        F_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        stride_qb,
        stride_qt,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        scale_q,
        s_bf16,
        z_scale,
        ROTARY: tl.constexpr,
        SPLIT_BF16: tl.constexpr,
        BLOCK_T: tl.constexpr,
        STRIDE_F_H: tl.constexpr = 0,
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

        # Compute SFU trig (if ROTARY) and 14-bit Dekker helical coordinates ONCE per KV group
        if ROTARY:
            freq = tl.load(F_ptr + hk * STRIDE_F_H + offs_p).to(tl.float32)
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

        # K: [124*H_Q + hk*124 .. +124] -> (B, H_KV, T, 128)
        k_in = row_base + (124 * H_Q + hk * 124) + p2
        k_out = ((b * H_KV + hk) * T + offs_t64[:, None]) * 128 + p2
        k0 = tl.load(QKV_ptr + k_in, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + k_in + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        kc0 = k0 * cos_p - k1 * sin_p
        kc1 = k0 * sin_p + k1 * cos_p
        tl.store(K_ptr + k_out, tl.where(is_content_qk, kc0, s_bf16), mask=mask)
        tl.store(K_ptr + k_out + 1, tl.where(is_content_qk, kc1, z_pair), mask=mask)

        # V: [124*(H_Q + H_KV) + hk*128 .. +128] -> all 64 rotary pairs (-phi)
        v_in = row_base + (124 * (H_Q + H_KV) + hk * 128) + p2
        v0 = tl.load(QKV_ptr + v_in, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(QKV_ptr + v_in + 1, mask=mask, other=0.0).to(tl.float32)
        tl.store(V_ptr + k_out, v0 * cos_p + v1 * sin_p, mask=mask)
        tl.store(V_ptr + k_out + 1, -v0 * sin_p + v1 * cos_p, mask=mask)

        # Q: reuse register cos_p, sin_p, z_pair across all G query heads in this KV group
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
    def _gqa_qkvu_124_4_jac_fwd_kernel(
        QKV_ptr,
        C_ptr,
        BKEY_ptr,
        LAM_ptr,
        F_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        stride_qb,
        stride_qt,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        scale_q,
        s_bf16,
        z_scale,
        ROTARY: tl.constexpr,
        SPLIT_BF16: tl.constexpr,
        BLOCK_T: tl.constexpr,
        STRIDE_F_H: tl.constexpr = 0,
    ):
        """Fused 124+4 Dekker QKV assembly with key-only Jacobian measure bias `b_key = beta * log(g + eps)`."""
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
        b_key = tl.load(BKEY_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        lam = tl.load(LAM_ptr + hk).to(tl.float32)

        if ROTARY:
            freq = tl.load(F_ptr + hk * STRIDE_F_H + offs_p).to(tl.float32)
            phi = c[:, None] * freq[None, :]
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)
        else:
            cos_p = 1.0
            sin_p = 0.0

        zq_full = (lam * c) * z_scale
        zk_full = (lam * c + b_key) * z_scale
        if SPLIT_BF16:
            zq_hi = zq_full.to(tl.bfloat16).to(tl.float32)
            zq_lo = (zq_full - zq_hi).to(tl.bfloat16).to(tl.float32)
            zk_hi = zk_full.to(tl.bfloat16).to(tl.float32)
            zk_lo = (zk_full - zk_hi).to(tl.bfloat16).to(tl.float32)
        else:
            zq_hi = zq_full
            zq_lo = tl.zeros_like(zq_full)
            zk_hi = zk_full
            zk_lo = tl.zeros_like(zk_full)
        zq_pair = tl.where(is_hi_pair, zq_hi[:, None], zq_lo[:, None])
        zk_pair = tl.where(is_hi_pair, zk_hi[:, None], zk_lo[:, None])

        row_base = b * stride_qb + offs_t64[:, None] * stride_qt
        p2 = (2 * offs_p[None, :]).to(tl.int64)

        k_in = row_base + (124 * H_Q + hk * 124) + p2
        k_out = ((b * H_KV + hk) * T + offs_t64[:, None]) * 128 + p2
        k0 = tl.load(QKV_ptr + k_in, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + k_in + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        kc0 = k0 * cos_p - k1 * sin_p
        kc1 = k0 * sin_p + k1 * cos_p
        tl.store(K_ptr + k_out, tl.where(is_content_qk, kc0, s_bf16), mask=mask)
        tl.store(K_ptr + k_out + 1, tl.where(is_content_qk, kc1, zk_pair), mask=mask)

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
            tl.store(Q_ptr + q_out, tl.where(is_content_qk, qc0, -zq_pair), mask=mask)
            tl.store(Q_ptr + q_out + 1, tl.where(is_content_qk, qc1, s_bf16), mask=mask)

    @triton.jit
    def _gqa_qkvu_124_4_jac_bwd_kernel(
        DQ_ptr,
        DK_ptr,
        DV_ptr,
        QKV_ptr,
        C_ptr,
        LAM_ptr,
        F_ptr,
        DQKV_ptr,
        DC_ptr,
        DBKEY_ptr,
        DLAM_ptr,
        stride_qb,
        stride_qt,
        stride_dqb,
        stride_dqt,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        scale_q,
        z_scale,
        ROTARY: tl.constexpr,
        BLOCK_T: tl.constexpr,
        STRIDE_F_H: tl.constexpr = 0,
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
        freq = tl.load(F_ptr + hk * STRIDE_F_H + offs_p).to(tl.float32)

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
        dzk_acc = tl.where(is_hi_pair & mask, dky1, 0.0)
        dzq_acc = tl.zeros([BLOCK_T, 64], dtype=tl.float32)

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
            dzq_acc += tl.where(is_hi_pair & mask, -dqy0, 0.0)

        dzk_t = tl.sum(dzk_acc, axis=1)
        dz_tot = dzk_t + tl.sum(dzq_acc, axis=1)
        dc_t = tl.sum(dphi_acc, axis=1) + dz_tot * (lam * z_scale)
        tl.store(DC_ptr + c_off, dc_t, mask=mask_t)
        tl.store(DBKEY_ptr + c_off, dzk_t * z_scale, mask=mask_t)
        tl.atomic_add(DLAM_ptr + hk, tl.sum(dz_tot * c * z_scale, axis=0))

    @triton.jit
    def _gqa_qkvu_124_4_bwd_kernel(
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
        stride_qb,
        stride_qt,
        stride_dqb,
        stride_dqt,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        scale_q,
        z_scale,
        ROTARY: tl.constexpr,
        BLOCK_T: tl.constexpr,
        STRIDE_F_H: tl.constexpr = 0,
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
        freq = tl.load(F_ptr + hk * STRIDE_F_H + offs_p).to(tl.float32)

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

        # K backward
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

        # V backward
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

        # Q backward across all G query heads in group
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
    def _gqa_out_rotary_128_fwd_kernel(
        X_ptr,
        C_ptr,
        F_ptr,
        Y_ptr,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        BLOCK_T: tl.constexpr,
        STRIDE_F_H: tl.constexpr = 0,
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
        freq = tl.load(F_ptr + hk * STRIDE_F_H + offs_p).to(tl.float32)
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
    def _gqa_out_rotary_128_bwd_kernel(
        DY_ptr,
        X_ptr,
        C_ptr,
        F_ptr,
        DX_ptr,
        DC_ptr,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        BLOCK_T: tl.constexpr,
        STRIDE_F_H: tl.constexpr = 0,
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
        freq = tl.load(F_ptr + hk * STRIDE_F_H + offs_p).to(tl.float32)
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
    def _gqa_decode_step_124_4_kernel(
        QKVU_ptr,
        EMA_ptr,
        CLK_ptr,
        STEP_CLK_ptr,
        GAM_LOGIT_ptr,
        ALPHA_ptr,
        EPS_LOGIT_ptr,
        ETA_ptr,
        F_ptr,
        POS_ptr,
        Q_OUT_ptr,
        KCACHE_ptr,
        VCACHE_ptr,
        stride_qkvu_b,
        stride_kcache_b,
        stride_kcache_h,
        stride_kcache_t,
        max_cache_len,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        D_G: tl.constexpr,
        N_ZERO_FLOOR: tl.constexpr,
        LINEAR_CLOCK: tl.constexpr,
        FOX_CLOCK: tl.constexpr,
        PER_BATCH_POS: tl.constexpr,
        max_gamma,
        max_eps,
        scale_q,
        s_bf16,
        z_scale,
        SPLIT_BF16: tl.constexpr,
        JAC_BETA_ptr=None,
        jac_eps=1e-4,
        USE_JACOBIAN: tl.constexpr = False,
        STRIDE_F_H: tl.constexpr = 0,
    ):
        """Single-pass T=1 GQA decode: EMA/linear/FoX clock + role-split floor + SFU trig + Dekker Q/K + KV-cache write."""
        b = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1).to(tl.int64)
        H_Q: tl.constexpr = H_KV * G
        QKV_DIM: tl.constexpr = 124 * H_Q + 252 * H_KV
        pos = tl.load(POS_ptr + (b if PER_BATCH_POS else 0)).to(tl.int64)
        pos_ok = (pos >= 0) & (pos < max_cache_len)

        if FOX_CLOCK:
            g_raw = tl.load(QKVU_ptr + b * stride_qkvu_b + QKV_DIM + hk).to(tl.float32)
            b_val = tl.load(GAM_LOGIT_ptr + hk).to(tl.float32)
            neg_l = -(g_raw + b_val)
            g = tl.where(neg_l > 20.0, neg_l, tl.log(1.0 + tl.exp(neg_l)))
        elif LINEAR_CLOCK:
            g_raw = tl.load(QKVU_ptr + b * stride_qkvu_b + QKV_DIM + hk).to(tl.float32)
            b_val = tl.load(GAM_LOGIT_ptr + hk).to(tl.float32)
            g = tl.sigmoid(g_raw + b_val)
        else:
            # 1. Load & L2-normalize incoming probe u_{b, hk} and previous EMA state S_{t-1}
            offs_dg = tl.arange(0, D_G)
            u_base = b * stride_qkvu_b + QKV_DIM + hk * D_G
            u = tl.load(QKVU_ptr + u_base + offs_dg).to(tl.float32)
            u_norm_denom = tl.maximum(tl.sqrt(tl.sum(u * u, axis=0)), 1e-8)
            u_f = u / u_norm_denom

            ema_base = (b * H_KV + hk) * D_G
            s_prev = tl.load(EMA_ptr + ema_base + offs_dg).to(tl.float32)
            s_norm_denom = tl.sqrt(tl.sum(s_prev * s_prev, axis=0) + 1e-6)
            s_norm = s_prev / s_norm_denom

            g_logit = tl.load(GAM_LOGIT_ptr + hk).to(tl.float32)
            gamma = max_gamma * tl.sigmoid(g_logit)
            s_new = gamma * s_prev + (1.0 - gamma) * u_f
            tl.store(EMA_ptr + ema_base + offs_dg, s_new, mask=(offs_dg < D_G) & pos_ok)

            # 2. Cosine novelty + role-split floor tick (eps_k == 0 for hk < N_ZERO_FLOOR) + cumulative clock update
            cos_sim = tl.sum(u_f * s_norm, axis=0)
            novelty = tl.minimum(tl.maximum(1.0 - cos_sim, 0.0), 2.0)
            a_val = tl.load(ALPHA_ptr + hk).to(tl.float32)
            kappa = tl.where(a_val > 20.0, a_val, tl.log(1.0 + tl.exp(a_val)))
            has_floor = hk >= N_ZERO_FLOOR
            e_logit = tl.load(EPS_LOGIT_ptr + tl.maximum(hk - N_ZERO_FLOOR, 0), mask=has_floor, other=0.0).to(tl.float32)
            eps = tl.where(has_floor, max_eps * tl.sigmoid(e_logit), 0.0)
            scaled = kappa * novelty
            exp_neg2 = tl.exp(-2.0 * scaled)
            tanh_v = (1.0 - exp_neg2) / (1.0 + exp_neg2)
            g = eps + (1.0 - eps) * tanh_v

        clk_idx = b * H_KV + hk
        c_new = tl.load(CLK_ptr + clk_idx).to(tl.float32) + g
        tl.store(CLK_ptr + clk_idx, c_new, mask=pos_ok)
        tl.store(STEP_CLK_ptr + clk_idx, c_new)

        # 3. SFU rotary trig (skipped for FoX) & 14-bit Dekker coordinates
        offs_p = tl.arange(0, 64)
        is_content_qk = offs_p < 62
        is_hi_pair = offs_p == 62
        if FOX_CLOCK:
            cos_p = 1.0
            sin_p = 0.0
            lam = 1.0
        else:
            freq = tl.load(F_ptr + hk * STRIDE_F_H + offs_p).to(tl.float32)
            phi = c_new * freq
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)
            eta_val = tl.load(ETA_ptr + hk).to(tl.float32)
            lam = tl.where(eta_val > 20.0, eta_val, tl.log(1.0 + tl.exp(eta_val)))
        zq_full = (lam * c_new) * z_scale
        if USE_JACOBIAN:
            j_beta = tl.load(JAC_BETA_ptr + hk).to(tl.float32)
            b_key = j_beta * tl.log(tl.maximum(g, 0.0) + jac_eps)
            zk_full = (lam * c_new + b_key) * z_scale
        else:
            zk_full = zq_full
        if SPLIT_BF16:
            zq_hi = zq_full.to(tl.bfloat16).to(tl.float32)
            zq_lo = (zq_full - zq_hi).to(tl.bfloat16).to(tl.float32)
            zk_hi = zk_full.to(tl.bfloat16).to(tl.float32)
            zk_lo = (zk_full - zk_hi).to(tl.bfloat16).to(tl.float32)
        else:
            zq_hi = zq_full
            zq_lo = 0.0
            zk_hi = zk_full
            zk_lo = 0.0
        zq_pair = tl.where(is_hi_pair, zq_hi, zq_lo)
        zk_pair = tl.where(is_hi_pair, zk_hi, zk_lo)

        # 4. Rotate K (124+4) and V (128, -phi) directly into KV cache at POS_ptr (bounds-masked against max_cache_len)
        valid_pos = (offs_p < 64) & pos_ok
        p2 = (2 * offs_p).to(tl.int64)
        row_in = b * stride_qkvu_b
        kv_cache_off = b * stride_kcache_b + hk * stride_kcache_h + pos * stride_kcache_t + p2

        k_in = row_in + (124 * H_Q + hk * 124) + p2
        k0 = tl.load(QKVU_ptr + k_in, mask=is_content_qk, other=0.0).to(tl.float32)
        k1 = tl.load(QKVU_ptr + k_in + 1, mask=is_content_qk, other=0.0).to(tl.float32)
        tl.store(KCACHE_ptr + kv_cache_off, tl.where(is_content_qk, k0 * cos_p - k1 * sin_p, s_bf16), mask=valid_pos)
        tl.store(KCACHE_ptr + kv_cache_off + 1, tl.where(is_content_qk, k0 * sin_p + k1 * cos_p, zk_pair), mask=valid_pos)

        v_in = row_in + (124 * (H_Q + H_KV) + hk * 128) + p2
        v0 = tl.load(QKVU_ptr + v_in).to(tl.float32)
        v1 = tl.load(QKVU_ptr + v_in + 1).to(tl.float32)
        tl.store(VCACHE_ptr + kv_cache_off, v0 * cos_p + v1 * sin_p, mask=valid_pos)
        tl.store(VCACHE_ptr + kv_cache_off + 1, -v0 * sin_p + v1 * cos_p, mask=valid_pos)

        # 5. Rotate all G Query heads in this KV group into Q_OUT (B, H_Q, 1, 128)
        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            q_in = row_in + hq * 124 + p2
            q_out = (b * H_Q + hq) * 128 + p2
            q0 = tl.load(QKVU_ptr + q_in, mask=is_content_qk, other=0.0).to(tl.float32)
            q1 = tl.load(QKVU_ptr + q_in + 1, mask=is_content_qk, other=0.0).to(tl.float32)
            qc0 = (q0 * cos_p - q1 * sin_p) * scale_q
            qc1 = (q0 * sin_p + q1 * cos_p) * scale_q
            tl.store(Q_OUT_ptr + q_out, tl.where(is_content_qk, qc0, -zq_pair))
            tl.store(Q_OUT_ptr + q_out + 1, tl.where(is_content_qk, qc1, s_bf16))

    @triton.jit
    def _std_gqa_rope_128_fwd_kernel(
        QKV_ptr,
        F_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Matched fused Triton RoPE forward kernel for fair `StandardRoPEGQA` baseline comparisons."""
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
        v0 = tl.load(QKV_ptr + v_in, mask=mask, other=0.0)
        v1 = tl.load(QKV_ptr + v_in + 1, mask=mask, other=0.0)
        tl.store(V_ptr + k_out, v0, mask=mask)
        tl.store(V_ptr + k_out + 1, v1, mask=mask)

        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            q_in = row_base + hq * 128 + p2
            q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
            q0 = tl.load(QKV_ptr + q_in, mask=mask, other=0.0).to(tl.float32)
            q1 = tl.load(QKV_ptr + q_in + 1, mask=mask, other=0.0).to(tl.float32)
            tl.store(Q_ptr + q_out, q0 * cos_p - q1 * sin_p, mask=mask)
            tl.store(Q_ptr + q_out + 1, q0 * sin_p + q1 * cos_p, mask=mask)

    @triton.jit
    def _std_gqa_rope_128_bwd_kernel(
        DQ_ptr,
        DK_ptr,
        DV_ptr,
        F_ptr,
        DQKV_ptr,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        BLOCK_T: tl.constexpr,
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
    def _std_gqa_decode_step_128_kernel(
        QKV_ptr,
        F_ptr,
        POS_ptr,
        Q_OUT_ptr,
        KCACHE_ptr,
        VCACHE_ptr,
        stride_qkv_b,
        stride_kcache_b,
        stride_kcache_h,
        stride_kcache_t,
        max_cache_len,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        PER_BATCH_POS: tl.constexpr,
        USE_ROPE: tl.constexpr = True,
    ):
        """Matched fused single-kernel T=1 RoPE/NoPE + KV-cache-write decode for `StandardRoPEGQA`."""
        b = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1).to(tl.int64)
        H_Q: tl.constexpr = H_KV * G

        pos = tl.load(POS_ptr + (b if PER_BATCH_POS else 0)).to(tl.int64)
        offs_p = tl.arange(0, 64)
        valid_pos = (offs_p < 64) & (pos >= 0) & (pos < max_cache_len)
        if USE_ROPE:
            freq = tl.load(F_ptr + offs_p).to(tl.float32)
            phi = pos.to(tl.float32) * freq
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)

        p2 = (2 * offs_p).to(tl.int64)
        row_in = b * stride_qkv_b
        kv_off = b * stride_kcache_b + hk * stride_kcache_h + pos * stride_kcache_t + p2

        k_in = row_in + (128 * H_Q + hk * 128) + p2
        if USE_ROPE:
            k0 = tl.load(QKV_ptr + k_in).to(tl.float32)
            k1 = tl.load(QKV_ptr + k_in + 1).to(tl.float32)
            tl.store(KCACHE_ptr + kv_off, k0 * cos_p - k1 * sin_p, mask=valid_pos)
            tl.store(KCACHE_ptr + kv_off + 1, k0 * sin_p + k1 * cos_p, mask=valid_pos)
        else:
            tl.store(KCACHE_ptr + kv_off, tl.load(QKV_ptr + k_in), mask=valid_pos)
            tl.store(KCACHE_ptr + kv_off + 1, tl.load(QKV_ptr + k_in + 1), mask=valid_pos)

        v_in = row_in + (128 * (H_Q + H_KV) + hk * 128) + p2
        tl.store(VCACHE_ptr + kv_off, tl.load(QKV_ptr + v_in), mask=valid_pos)
        tl.store(VCACHE_ptr + kv_off + 1, tl.load(QKV_ptr + v_in + 1), mask=valid_pos)

        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            q_in = row_in + hq * 128 + p2
            q_out = (b * H_Q + hq) * 128 + p2
            if USE_ROPE:
                q0 = tl.load(QKV_ptr + q_in).to(tl.float32)
                q1 = tl.load(QKV_ptr + q_in + 1).to(tl.float32)
                tl.store(Q_OUT_ptr + q_out, q0 * cos_p - q1 * sin_p)
                tl.store(Q_OUT_ptr + q_out + 1, q0 * sin_p + q1 * cos_p)
            else:
                tl.store(Q_OUT_ptr + q_out, tl.load(QKV_ptr + q_in))
                tl.store(Q_OUT_ptr + q_out + 1, tl.load(QKV_ptr + q_in + 1))


# ---------------------------------------------------------------------------
# 3. PyTorch Custom Op Registrations (`torch.compile`-Compatible, 0 Graph Breaks)
# ---------------------------------------------------------------------------


def _reshape_inv_freq_kv(inv_freq_f32: torch.Tensor, h_kv: int) -> torch.Tensor:
    """Reshape `inv_freq` `(64,)` or per-KV-group `(H_kv, 64)` into `(1, 1 or H_kv, 1, 64)`."""
    if inv_freq_f32.ndim == 1 and inv_freq_f32.shape == (64,):
        return inv_freq_f32.view(1, 1, 1, 64)
    if inv_freq_f32.ndim == 2 and inv_freq_f32.shape == (h_kv, 64):
        return inv_freq_f32.view(1, h_kv, 1, 64)
    raise ValueError(f"inv_freq must have shape (64,) or ({h_kv}, 64), got {tuple(inv_freq_f32.shape)}")


def _triton_inv_freq_stride_h(inv_freq_f32: torch.Tensor, h_kv: int) -> int:
    """Validate `inv_freq` shape before Triton launch and return row stride `0` for `(64,)` or `stride(0)` for `(H_kv, 64)`."""
    if inv_freq_f32.ndim == 1 and inv_freq_f32.shape == (64,):
        return 0
    if inv_freq_f32.ndim == 2 and inv_freq_f32.shape == (h_kv, 64):
        return int(inv_freq_f32.stride(0))
    raise ValueError(f"inv_freq must have shape (64,) or ({h_kv}, 64), got {tuple(inv_freq_f32.shape)}")


def _pytorch_gqa_qkvu_124_4_ref(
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
        q_c = q_raw.view(B, T, h_q, 62, 2).permute(0, 2, 1, 3, 4)  # (B, Hq, T, 62, 2)
        k_c = k_raw.view(B, T, h_kv, 62, 2).permute(0, 2, 1, 3, 4)  # (B, Hkv, T, 62, 2)
        v_c = v_raw.view(B, T, h_kv, 64, 2).permute(0, 2, 1, 3, 4)  # (B, Hkv, T, 64, 2)

        phi_64 = clock_f32.unsqueeze(-1) * _reshape_inv_freq_kv(inv_freq_f32, h_kv)  # (B, Hkv, T, 64)
        cos_kv = torch.cos(phi_64)
        sin_kv = torch.sin(phi_64)
        cos_q = cos_kv[:, :, :, :62].repeat_interleave(g_rep, dim=1)
        sin_q = sin_kv[:, :, :, :62].repeat_interleave(g_rep, dim=1)

        qf = q_c.float()
        qy0 = (qf[..., 0] * cos_q - qf[..., 1] * sin_q) * Q_SCALE_124_TO_128
        qy1 = (qf[..., 0] * sin_q + qf[..., 1] * cos_q) * Q_SCALE_124_TO_128
        q_rot = torch.stack([qy0, qy1], dim=-1).flatten(-2).to(qkv_part.dtype)

        kf = k_c.float()
        ky0 = kf[..., 0] * cos_kv[:, :, :, :62] - kf[..., 1] * sin_kv[:, :, :, :62]
        ky1 = kf[..., 0] * sin_kv[:, :, :, :62] + kf[..., 1] * cos_kv[:, :, :, :62]
        k_rot = torch.stack([ky0, ky1], dim=-1).flatten(-2).to(qkv_part.dtype)

        vf = v_c.float()
        vy0 = vf[..., 0] * cos_kv + vf[..., 1] * sin_kv
        vy1 = -vf[..., 0] * sin_kv + vf[..., 1] * cos_kv
        v_rot = torch.stack([vy0, vy1], dim=-1).flatten(-2).to(qkv_part.dtype)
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
    q_tail_kv = torch.stack([-z_hi, s_t, -z_lo, s_t], dim=-1).to(qkv_part.dtype)
    q_tail = q_tail_kv.repeat_interleave(g_rep, dim=1)

    return (
        torch.cat([q_rot, q_tail], dim=-1).contiguous(),
        torch.cat([k_rot, k_tail], dim=-1).contiguous(),
        v_rot.clone(memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("sgr_v21::gqa_qkvu_124_4_fwd", mutates_args=())
def _gqa_qkvu_124_4_fwd_op(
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
        c_c = clock_f32.contiguous()
        l_c = lambdas_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        q_out = torch.empty((B, h_q, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        k_out = torch.empty((B, h_kv, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        v_out = torch.empty((B, h_kv, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _gqa_qkvu_124_4_fwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            qkv_part,
            c_c,
            l_c,
            f_c,
            q_out,
            k_out,
            v_out,
            qkv_part.stride(0),
            qkv_part.stride(1),
            T=T,
            H_KV=h_kv,
            G=G,
            scale_q=Q_SCALE_124_TO_128,
            s_bf16=S_BF16_ANCHOR,
            z_scale=Z_SCALE_128,
            ROTARY=bool(rotary_enabled),
            SPLIT_BF16=split_bf16,
            BLOCK_T=BLOCK_T,
            STRIDE_F_H=_triton_inv_freq_stride_h(f_c, h_kv),
        )
        return q_out, k_out, v_out
    return _pytorch_gqa_qkvu_124_4_ref(
        qkv_part, clock_f32, lambdas_f32, inv_freq_f32, h_q, h_kv, split_bf16, rotary_enabled=rotary_enabled
    )


@_gqa_qkvu_124_4_fwd_op.register_fake
def _(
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
    return (
        qkv_part.new_empty((B, h_q, T, 128)),
        qkv_part.new_empty((B, h_kv, T, 128)),
        qkv_part.new_empty((B, h_kv, T, 128)),
    )


@torch.library.custom_op("sgr_v21::gqa_qkvu_124_4_bwd", mutates_args=())
def _gqa_qkvu_124_4_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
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
        B, T, qkv_dim = qkv_part.shape
        G = h_q // h_kv
        dq_c = dq.contiguous()
        dk_c = dk.contiguous()
        dv_c = dv.contiguous()
        c_c = clock_f32.contiguous()
        l_c = lambdas_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        dqkv = torch.empty((B, T, qkv_dim), device=qkv_part.device, dtype=qkv_part.dtype)
        dc = torch.empty_like(c_c, dtype=torch.float32)
        dlam = torch.zeros_like(l_c, dtype=torch.float32)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _gqa_qkvu_124_4_bwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            dq_c,
            dk_c,
            dv_c,
            qkv_part,
            c_c,
            l_c,
            f_c,
            dqkv,
            dc,
            dlam,
            qkv_part.stride(0),
            qkv_part.stride(1),
            dqkv.stride(0),
            dqkv.stride(1),
            T=T,
            H_KV=h_kv,
            G=G,
            scale_q=Q_SCALE_124_TO_128,
            z_scale=Z_SCALE_128,
            ROTARY=bool(rotary_enabled),
            BLOCK_T=BLOCK_T,
            STRIDE_F_H=_triton_inv_freq_stride_h(f_c, h_kv),
        )
        return dqkv, dc.to(clock_f32.dtype), dlam.to(lambdas_f32.dtype)
    B, T, _ = qkv_part.shape
    G = h_q // h_kv
    q_raw, k_raw, v_raw = qkv_part.split([124 * h_q, 124 * h_kv, 128 * h_kv], dim=-1)
    if rotary_enabled:
        q_c = q_raw.view(B, T, h_q, 62, 2).permute(0, 2, 1, 3, 4).float()
        k_c = k_raw.view(B, T, h_kv, 62, 2).permute(0, 2, 1, 3, 4).float()
        v_c = v_raw.view(B, T, h_kv, 64, 2).permute(0, 2, 1, 3, 4).float()

        f_kv = _reshape_inv_freq_kv(inv_freq_f32, h_kv)
        phi_64 = clock_f32.unsqueeze(-1) * f_kv
        cos_kv = torch.cos(phi_64)
        sin_kv = torch.sin(phi_64)
        cos_q = cos_kv[:, :, :, :62].repeat_interleave(G, dim=1)
        sin_q = sin_kv[:, :, :, :62].repeat_interleave(G, dim=1)

        dq_rot = dq[:, :, :, :124].view(B, h_q, T, 62, 2).float()
        dk_rot = dk[:, :, :, :124].view(B, h_kv, T, 62, 2).float()
        dv_rot = dv.view(B, h_kv, T, 64, 2).float()

        qy0 = (q_c[..., 0] * cos_q - q_c[..., 1] * sin_q) * Q_SCALE_124_TO_128
        qy1 = (q_c[..., 0] * sin_q + q_c[..., 1] * cos_q) * Q_SCALE_124_TO_128
        dq0 = (dq_rot[..., 0] * cos_q + dq_rot[..., 1] * sin_q) * Q_SCALE_124_TO_128
        dq1 = (-dq_rot[..., 0] * sin_q + dq_rot[..., 1] * cos_q) * Q_SCALE_124_TO_128
        dq_in = torch.stack([dq0, dq1], dim=-1).flatten(-2).transpose(1, 2).reshape(B, T, 124 * h_q)

        cos_k62, sin_k62 = cos_kv[:, :, :, :62], sin_kv[:, :, :, :62]
        ky0 = k_c[..., 0] * cos_k62 - k_c[..., 1] * sin_k62
        ky1 = k_c[..., 0] * sin_k62 + k_c[..., 1] * cos_k62
        dk0 = dk_rot[..., 0] * cos_k62 + dk_rot[..., 1] * sin_k62
        dk1 = -dk_rot[..., 0] * sin_k62 + dk_rot[..., 1] * cos_k62
        dk_in = torch.stack([dk0, dk1], dim=-1).flatten(-2).transpose(1, 2).reshape(B, T, 124 * h_kv)

        vy0 = v_c[..., 0] * cos_kv + v_c[..., 1] * sin_kv
        vy1 = -v_c[..., 0] * sin_kv + v_c[..., 1] * cos_kv
        dv0 = dv_rot[..., 0] * cos_kv - dv_rot[..., 1] * sin_kv
        dv1 = dv_rot[..., 0] * sin_kv + dv_rot[..., 1] * cos_kv
        dv_in = torch.stack([dv0, dv1], dim=-1).flatten(-2).transpose(1, 2).reshape(B, T, 128 * h_kv)

        freq_62_kv = f_kv[..., :62]
        freq_62_q = freq_62_kv.repeat_interleave(G, dim=1) if freq_62_kv.shape[1] == h_kv else freq_62_kv
        freq_64 = f_kv
        dc_q = ((dq_rot[..., 1] * qy0 - dq_rot[..., 0] * qy1) * freq_62_q).sum(dim=-1).view(B, h_kv, G, T).sum(dim=2)
        dc_k = ((dk_rot[..., 1] * ky0 - dk_rot[..., 0] * ky1) * freq_62_kv).sum(dim=-1)
        dc_v = (-(dv_rot[..., 1] * vy0 - dv_rot[..., 0] * vy1) * freq_64).sum(dim=-1)
        dc_rot = dc_q + dc_k + dc_v
    else:
        dq_in = (dq[:, :, :, :124].float() * Q_SCALE_124_TO_128).transpose(1, 2).reshape(B, T, 124 * h_q)
        dk_in = dk[:, :, :, :124].float().transpose(1, 2).reshape(B, T, 124 * h_kv)
        dv_in = dv.float().transpose(1, 2).reshape(B, T, 128 * h_kv)
        dc_rot = 0.0

    dz_q = -dq[:, :, :, 124].float().view(B, h_kv, G, T).sum(dim=2)
    dz_k = dk[:, :, :, 125].float()
    dz = dz_q + dz_k

    dc = dc_rot + dz * (lambdas_f32.view(1, h_kv, 1) * Z_SCALE_128)
    dlam = (dz * clock_f32 * Z_SCALE_128).sum(dim=(0, 2))
    dqkv = torch.cat([dq_in, dk_in, dv_in], dim=-1).to(qkv_part.dtype).contiguous()
    return dqkv, dc.to(clock_f32.dtype).contiguous(), dlam.to(lambdas_f32.dtype).contiguous()


@_gqa_qkvu_124_4_bwd_op.register_fake
def _(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_part: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
    split_bf16: bool,
    rotary_enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(qkv_part, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, memory_format=torch.contiguous_format),
        torch.empty_like(lambdas_f32, memory_format=torch.contiguous_format),
    )


def _gqa_qkvu_setup_ctx(ctx, inputs, output):
    qkv_part, clock_f32, lambdas_f32, inv_freq_f32, h_q, h_kv, split_bf16, rotary_enabled = inputs
    ctx.save_for_backward(qkv_part, clock_f32, lambdas_f32, inv_freq_f32)
    ctx.h_q = h_q
    ctx.h_kv = h_kv
    ctx.split_bf16 = split_bf16
    ctx.rotary_enabled = rotary_enabled


def _gqa_qkvu_bwd(ctx, dq, dk, dv):
    qkv_part, clock_f32, lambdas_f32, inv_freq_f32 = ctx.saved_tensors
    dqkv, dc, dlam = _gqa_qkvu_124_4_bwd_op(
        dq,
        dk,
        dv,
        qkv_part,
        clock_f32,
        lambdas_f32,
        inv_freq_f32,
        ctx.h_q,
        ctx.h_kv,
        ctx.split_bf16,
        ctx.rotary_enabled,
    )
    return dqkv, dc, dlam, None, None, None, None, None


_gqa_qkvu_124_4_fwd_op.register_autograd(_gqa_qkvu_bwd, setup_context=_gqa_qkvu_setup_ctx)


def _pytorch_gqa_qkvu_124_4_jac_ref(
    qkv_part: torch.Tensor,
    clock_f32: torch.Tensor,
    key_bias_f32: torch.Tensor,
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

        phi_64 = clock_f32.unsqueeze(-1) * _reshape_inv_freq_kv(inv_freq_f32, h_kv)
        cos_kv = torch.cos(phi_64)
        sin_kv = torch.sin(phi_64)
        cos_q = cos_kv[:, :, :, :62].repeat_interleave(g_rep, dim=1)
        sin_q = sin_kv[:, :, :, :62].repeat_interleave(g_rep, dim=1)

        qf = q_c.float()
        qy0 = (qf[..., 0] * cos_q - qf[..., 1] * sin_q) * Q_SCALE_124_TO_128
        qy1 = (qf[..., 0] * sin_q + qf[..., 1] * cos_q) * Q_SCALE_124_TO_128
        q_rot = torch.stack([qy0, qy1], dim=-1).flatten(-2).to(qkv_part.dtype)

        kf = k_c.float()
        ky0 = kf[..., 0] * cos_kv[:, :, :, :62] - kf[..., 1] * sin_kv[:, :, :, :62]
        ky1 = kf[..., 0] * sin_kv[:, :, :, :62] + kf[..., 1] * cos_kv[:, :, :, :62]
        k_rot = torch.stack([ky0, ky1], dim=-1).flatten(-2).to(qkv_part.dtype)

        vf = v_c.float()
        vy0 = vf[..., 0] * cos_kv + vf[..., 1] * sin_kv
        vy1 = -vf[..., 0] * sin_kv + vf[..., 1] * cos_kv
        v_rot = torch.stack([vy0, vy1], dim=-1).flatten(-2).to(qkv_part.dtype)
    else:
        q_rot = (q_raw.view(B, T, h_q, 124).transpose(1, 2).float() * Q_SCALE_124_TO_128).to(qkv_part.dtype)
        k_rot = k_raw.view(B, T, h_kv, 124).transpose(1, 2)
        v_rot = v_raw.view(B, T, h_kv, 128).transpose(1, 2)

    lam_c = lambdas_f32.view(1, h_kv, 1) * clock_f32
    zq = lam_c * Z_SCALE_128
    zk = (lam_c + key_bias_f32.float()) * Z_SCALE_128
    if split_bf16:
        zq_hi_v = zq.to(torch.bfloat16).float()
        zq_hi = zq + (zq_hi_v - zq).detach()
        zq_lo = (zq - zq_hi_v).to(torch.bfloat16).float().detach()
        zk_hi_v = zk.to(torch.bfloat16).float()
        zk_hi = zk + (zk_hi_v - zk).detach()
        zk_lo = (zk - zk_hi_v).to(torch.bfloat16).float().detach()
    else:
        zq_hi, zq_lo = zq, torch.zeros_like(zq)
        zk_hi, zk_lo = zk, torch.zeros_like(zk)

    s_t = torch.full_like(zq_hi, S_BF16_ANCHOR)
    k_tail = torch.stack([s_t, zk_hi, s_t, zk_lo], dim=-1).to(qkv_part.dtype)
    q_tail_kv = torch.stack([-zq_hi, s_t, -zq_lo, s_t], dim=-1).to(qkv_part.dtype)
    q_tail = q_tail_kv.repeat_interleave(g_rep, dim=1)

    return (
        torch.cat([q_rot, q_tail], dim=-1).contiguous(),
        torch.cat([k_rot, k_tail], dim=-1).contiguous(),
        v_rot.clone(memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("sgr_v21::gqa_qkvu_124_4_jac_fwd", mutates_args=())
def _gqa_qkvu_124_4_jac_fwd_op(
    qkv_part: torch.Tensor,
    clock_f32: torch.Tensor,
    key_bias_f32: torch.Tensor,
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
        c_c = clock_f32.contiguous()
        b_c = key_bias_f32.float().contiguous()
        l_c = lambdas_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        q_out = torch.empty((B, h_q, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        k_out = torch.empty((B, h_kv, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        v_out = torch.empty((B, h_kv, T, 128), device=qkv_part.device, dtype=qkv_part.dtype)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _gqa_qkvu_124_4_jac_fwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            qkv_part,
            c_c,
            b_c,
            l_c,
            f_c,
            q_out,
            k_out,
            v_out,
            qkv_part.stride(0),
            qkv_part.stride(1),
            T=T,
            H_KV=h_kv,
            G=G,
            scale_q=Q_SCALE_124_TO_128,
            s_bf16=S_BF16_ANCHOR,
            z_scale=Z_SCALE_128,
            ROTARY=bool(rotary_enabled),
            SPLIT_BF16=split_bf16,
            BLOCK_T=BLOCK_T,
            STRIDE_F_H=_triton_inv_freq_stride_h(f_c, h_kv),
        )
        return q_out, k_out, v_out
    return _pytorch_gqa_qkvu_124_4_jac_ref(
        qkv_part, clock_f32, key_bias_f32, lambdas_f32, inv_freq_f32, h_q, h_kv, split_bf16, rotary_enabled=rotary_enabled
    )


@_gqa_qkvu_124_4_jac_fwd_op.register_fake
def _(
    qkv_part: torch.Tensor,
    clock_f32: torch.Tensor,
    key_bias_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
    split_bf16: bool,
    rotary_enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv_part.shape
    return (
        qkv_part.new_empty((B, h_q, T, 128)),
        qkv_part.new_empty((B, h_kv, T, 128)),
        qkv_part.new_empty((B, h_kv, T, 128)),
    )


@torch.library.custom_op("sgr_v21::gqa_qkvu_124_4_jac_bwd", mutates_args=())
def _gqa_qkvu_124_4_jac_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_part: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
    split_bf16: bool,
    rotary_enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if HAS_TRITON and qkv_part.is_cuda and qkv_part.stride(-1) == 1:
        B, T, qkv_dim = qkv_part.shape
        G = h_q // h_kv
        dq_c = dq.contiguous()
        dk_c = dk.contiguous()
        dv_c = dv.contiguous()
        c_c = clock_f32.contiguous()
        l_c = lambdas_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        dqkv = torch.empty((B, T, qkv_dim), device=qkv_part.device, dtype=qkv_part.dtype)
        dc = torch.empty_like(c_c, dtype=torch.float32)
        dbkey = torch.empty_like(c_c, dtype=torch.float32)
        dlam = torch.zeros_like(l_c, dtype=torch.float32)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _gqa_qkvu_124_4_jac_bwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            dq_c,
            dk_c,
            dv_c,
            qkv_part,
            c_c,
            l_c,
            f_c,
            dqkv,
            dc,
            dbkey,
            dlam,
            qkv_part.stride(0),
            qkv_part.stride(1),
            dqkv.stride(0),
            dqkv.stride(1),
            T=T,
            H_KV=h_kv,
            G=G,
            scale_q=Q_SCALE_124_TO_128,
            z_scale=Z_SCALE_128,
            ROTARY=bool(rotary_enabled),
            BLOCK_T=BLOCK_T,
            STRIDE_F_H=_triton_inv_freq_stride_h(f_c, h_kv),
        )
        return dqkv, dc.to(clock_f32.dtype), dbkey, dlam.to(lambdas_f32.dtype)
    dqkv, dc, dlam = _gqa_qkvu_124_4_bwd_op(
        dq, dk, dv, qkv_part, clock_f32, lambdas_f32, inv_freq_f32, h_q, h_kv, split_bf16, rotary_enabled
    )
    dbkey = (dk[:, :, :, 125].float() * Z_SCALE_128).contiguous()
    return dqkv, dc, dbkey, dlam


@_gqa_qkvu_124_4_jac_bwd_op.register_fake
def _(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_part: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
    split_bf16: bool,
    rotary_enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(qkv_part, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(lambdas_f32, memory_format=torch.contiguous_format),
    )


def _gqa_qkvu_jac_setup_ctx(ctx, inputs, output):
    qkv_part, clock_f32, _key_bias_f32, lambdas_f32, inv_freq_f32, h_q, h_kv, split_bf16, rotary_enabled = inputs
    ctx.save_for_backward(qkv_part, clock_f32, lambdas_f32, inv_freq_f32)
    ctx.h_q = h_q
    ctx.h_kv = h_kv
    ctx.split_bf16 = split_bf16
    ctx.rotary_enabled = rotary_enabled


def _gqa_qkvu_jac_bwd(ctx, dq, dk, dv):
    qkv_part, clock_f32, lambdas_f32, inv_freq_f32 = ctx.saved_tensors
    dqkv, dc, dbkey, dlam = _gqa_qkvu_124_4_jac_bwd_op(
        dq,
        dk,
        dv,
        qkv_part,
        clock_f32,
        lambdas_f32,
        inv_freq_f32,
        ctx.h_q,
        ctx.h_kv,
        ctx.split_bf16,
        ctx.rotary_enabled,
    )
    return dqkv, dc, dbkey, dlam, None, None, None, None, None


_gqa_qkvu_124_4_jac_fwd_op.register_autograd(_gqa_qkvu_jac_bwd, setup_context=_gqa_qkvu_jac_setup_ctx)


def _pytorch_gqa_out_rotary_128_ref(
    attn_out: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> torch.Tensor:
    B, Hq, T, _ = attn_out.shape
    Hkv = clock_f32.shape[1]
    G = Hq // Hkv
    phi = clock_f32.unsqueeze(-1) * _reshape_inv_freq_kv(inv_freq_f32, Hkv)
    cos_q = torch.cos(phi).repeat_interleave(G, dim=1)
    sin_q = torch.sin(phi).repeat_interleave(G, dim=1)
    xf = attn_out.view(B, Hq, T, 64, 2).float()
    y0 = xf[..., 0] * cos_q - xf[..., 1] * sin_q
    y1 = xf[..., 0] * sin_q + xf[..., 1] * cos_q
    return torch.stack([y0, y1], dim=-1).flatten(-2).to(attn_out.dtype).transpose(1, 2).contiguous().view(B, T, Hq * 128)


@torch.library.custom_op("sgr_v21::gqa_out_rotary_128_fwd", mutates_args=())
def _gqa_out_rotary_128_fwd_op(
    attn_out: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> torch.Tensor:
    if HAS_TRITON and attn_out.is_cuda:
        B, Hq, T, _ = attn_out.shape
        Hkv = clock_f32.shape[1]
        G = Hq // Hkv
        x_c = attn_out.contiguous()
        c_c = clock_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        y_out = torch.empty((B, T, Hq * 128), device=attn_out.device, dtype=attn_out.dtype)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _gqa_out_rotary_128_fwd_kernel[(B * Hkv, triton.cdiv(T, BLOCK_T))](
            x_c, c_c, f_c, y_out, T=T, H_KV=Hkv, G=G, BLOCK_T=BLOCK_T,
            STRIDE_F_H=_triton_inv_freq_stride_h(f_c, Hkv),
        )
        return y_out
    return _pytorch_gqa_out_rotary_128_ref(attn_out, clock_f32, inv_freq_f32)


@_gqa_out_rotary_128_fwd_op.register_fake
def _(attn_out: torch.Tensor, clock_f32: torch.Tensor, inv_freq_f32: torch.Tensor) -> torch.Tensor:
    B, Hq, T, _ = attn_out.shape
    return attn_out.new_empty((B, T, Hq * 128))


@torch.library.custom_op("sgr_v21::gqa_out_rotary_128_bwd", mutates_args=())
def _gqa_out_rotary_128_bwd_op(
    dy_btd: torch.Tensor,
    attn_out: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if HAS_TRITON and attn_out.is_cuda:
        B, Hq, T, _ = attn_out.shape
        Hkv = clock_f32.shape[1]
        G = Hq // Hkv
        dy_c = dy_btd.contiguous()
        x_c = attn_out.contiguous()
        c_c = clock_f32.contiguous()
        f_c = inv_freq_f32.contiguous()
        dx = torch.empty_like(x_c)
        dc = torch.empty_like(c_c, dtype=torch.float32)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _gqa_out_rotary_128_bwd_kernel[(B * Hkv, triton.cdiv(T, BLOCK_T))](
            dy_c, x_c, c_c, f_c, dx, dc, T=T, H_KV=Hkv, G=G, BLOCK_T=BLOCK_T,
            STRIDE_F_H=_triton_inv_freq_stride_h(f_c, Hkv),
        )
        return dx, dc.to(clock_f32.dtype)
    B, Hq, T, _ = attn_out.shape
    Hkv = clock_f32.shape[1]
    G = Hq // Hkv
    f_kv = _reshape_inv_freq_kv(inv_freq_f32, Hkv)
    phi = clock_f32.unsqueeze(-1) * f_kv
    cos_q = torch.cos(phi).repeat_interleave(G, dim=1)
    sin_q = torch.sin(phi).repeat_interleave(G, dim=1)
    xf = attn_out.view(B, Hq, T, 64, 2).float()
    dyf = dy_btd.view(B, T, Hq, 64, 2).transpose(1, 2).float()
    y0 = xf[..., 0] * cos_q - xf[..., 1] * sin_q
    y1 = xf[..., 0] * sin_q + xf[..., 1] * cos_q
    dx0 = dyf[..., 0] * cos_q + dyf[..., 1] * sin_q
    dx1 = -dyf[..., 0] * sin_q + dyf[..., 1] * cos_q
    dx = torch.stack([dx0, dx1], dim=-1).flatten(-2).to(attn_out.dtype).contiguous()
    f_q = f_kv.repeat_interleave(G, dim=1) if f_kv.shape[1] == Hkv else f_kv
    dc_q = ((dyf[..., 1] * y0 - dyf[..., 0] * y1) * f_q).sum(dim=-1)
    dc = dc_q.view(B, Hkv, G, T).sum(dim=2).to(clock_f32.dtype).contiguous()
    return dx, dc


@_gqa_out_rotary_128_bwd_op.register_fake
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


def _gqa_out_setup_ctx(ctx, inputs, output):
    attn_out, clock_f32, inv_freq_f32 = inputs
    ctx.save_for_backward(attn_out, clock_f32, inv_freq_f32)


def _gqa_out_bwd(ctx, dy):
    attn_out, clock_f32, inv_freq_f32 = ctx.saved_tensors
    dx, dc = _gqa_out_rotary_128_bwd_op(dy, attn_out, clock_f32, inv_freq_f32)
    return dx, dc, None


_gqa_out_rotary_128_fwd_op.register_autograd(_gqa_out_bwd, setup_context=_gqa_out_setup_ctx)


@torch.library.custom_op("sgr_v21::std_gqa_rope_128_fwd", mutates_args=())
def _std_gqa_rope_128_fwd_op(
    qkv: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    if HAS_TRITON and qkv.is_cuda:
        G = h_q // h_kv
        qkv_c = qkv.contiguous()
        f_c = inv_freq_f32.contiguous()
        q_out = torch.empty((B, h_q, T, 128), device=qkv.device, dtype=qkv.dtype)
        k_out = torch.empty((B, h_kv, T, 128), device=qkv.device, dtype=qkv.dtype)
        v_out = torch.empty((B, h_kv, T, 128), device=qkv.device, dtype=qkv.dtype)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _std_gqa_rope_128_fwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            qkv_c, f_c, q_out, k_out, v_out, T=T, H_KV=h_kv, G=G, BLOCK_T=BLOCK_T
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


@_std_gqa_rope_128_fwd_op.register_fake
def _(qkv: torch.Tensor, inv_freq_f32: torch.Tensor, h_q: int, h_kv: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    return qkv.new_empty((B, h_q, T, 128)), qkv.new_empty((B, h_kv, T, 128)), qkv.new_empty((B, h_kv, T, 128))


@torch.library.custom_op("sgr_v21::std_gqa_rope_128_bwd", mutates_args=())
def _std_gqa_rope_128_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
) -> torch.Tensor:
    B, _, T, _ = dq.shape
    row_dim = 128 * (h_q + 2 * h_kv)
    if HAS_TRITON and dq.is_cuda:
        G = h_q // h_kv
        dqkv = torch.empty((B, T, row_dim), device=dq.device, dtype=dq.dtype)
        BLOCK_T = 16 if T >= 16 else triton.next_power_of_2(max(1, T))
        _std_gqa_rope_128_bwd_kernel[(B * h_kv, triton.cdiv(T, BLOCK_T))](
            dq.contiguous(),
            dk.contiguous(),
            dv.contiguous(),
            inv_freq_f32.contiguous(),
            dqkv,
            T=T,
            H_KV=h_kv,
            G=G,
            BLOCK_T=BLOCK_T,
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
        [
            dq_in.to(dq.dtype).transpose(1, 2).reshape(B, T, 128 * h_q),
            dk_in.to(dq.dtype).transpose(1, 2).reshape(B, T, 128 * h_kv),
            dv.transpose(1, 2).reshape(B, T, 128 * h_kv),
        ],
        dim=-1,
    ).contiguous()


@_std_gqa_rope_128_bwd_op.register_fake
def _(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    h_q: int,
    h_kv: int,
) -> torch.Tensor:
    B, _, T, _ = dq.shape
    return dq.new_empty((B, T, 128 * (h_q + 2 * h_kv)))


def _std_rope_setup_ctx(ctx, inputs, output):
    _, inv_freq_f32, h_q, h_kv = inputs
    ctx.save_for_backward(inv_freq_f32)
    ctx.h_q = h_q
    ctx.h_kv = h_kv


def _std_rope_bwd(ctx, dq, dk, dv):
    (inv_freq_f32,) = ctx.saved_tensors
    return _std_gqa_rope_128_bwd_op(dq, dk, dv, inv_freq_f32, ctx.h_q, ctx.h_kv), None, None, None


_std_gqa_rope_128_fwd_op.register_autograd(_std_rope_bwd, setup_context=_std_rope_setup_ctx)


# ---------------------------------------------------------------------------
# 4. Drop-In `HelicalStateGatedGQA` (`v2.1`) and Matched `StandardRoPEGQA`
# ---------------------------------------------------------------------------


def _validate_vault_mscale_args(orig_max_len: int, coeff: float, power: float) -> Tuple[int, float, float]:
    """Validate causal `vault_mscale` arguments, rejecting booleans, non-finite values, and invalid domains."""
    if isinstance(orig_max_len, bool) or (isinstance(orig_max_len, float) and not math.isfinite(orig_max_len)):
        raise ValueError(f"orig_max_len must be a finite integer >= 1, got {orig_max_len!r}")
    try:
        orig_i = int(orig_max_len)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"orig_max_len must be a finite integer >= 1, got {orig_max_len!r}") from exc
    if orig_i < 1:
        raise ValueError(f"orig_max_len must be >= 1, got {orig_max_len!r}")
    if isinstance(coeff, bool):
        raise ValueError(f"coeff must be a finite float >= 0, got {coeff!r}")
    coeff_f = float(coeff)
    if not (math.isfinite(coeff_f) and coeff_f >= 0.0):
        raise ValueError(f"coeff must be finite and >= 0, got {coeff!r}")
    if isinstance(power, bool):
        raise ValueError(f"power must be a finite float > 0, got {power!r}")
    power_f = float(power)
    if not (math.isfinite(power_f) and power_f > 0.0):
        raise ValueError(f"power must be finite and > 0, got {power!r}")
    return orig_i, coeff_f, power_f


class HelicalStateGatedGQA(nn.Module):
    """Drop-in Llama-3 / Qwen-2.5 Grouped-Query Attention (`d_head = 128`) with v2.1 Helical State-Gated RoPE."""

    def __init__(
        self,
        d_model: int = 2048,
        n_heads: int = 16,
        n_kv_heads: int = 4,
        d_gate: int = 32,
        rope_base: float = 500_000.0,
        max_gamma: float = 0.95,
        max_eps: float = 1.0,
        n_zero_floor_groups: Optional[int] = None,
        clock_mode: str = "ema",
        split_bf16: bool = True,
        enable_jacobian: bool = False,
        jacobian_eps: float = 1e-4,
        jacobian_beta: float = 1.0,
        jacobian_ruler_zero: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if d_model // n_heads != 128:
            raise ValueError(f"HelicalStateGatedGQA requires d_head=128, got {d_model // n_heads}")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads={n_heads} must be a multiple of n_kv_heads={n_kv_heads}")
        if clock_mode not in ("ema", "linear", "fox"):
            raise ValueError(f"clock_mode must be 'ema', 'linear', or 'fox', got {clock_mode!r}")
        if clock_mode == "ema" and d_gate not in (16, 32, 64, 128):
            raise ValueError(f"d_gate must be a power-of-two in {{16, 32, 64, 128}}, got {d_gate}")
        if n_zero_floor_groups is None:
            n_zero_floor = 1 if n_kv_heads > 1 else 0
        else:
            if not (0 <= n_zero_floor_groups <= n_kv_heads):
                raise ValueError(f"n_zero_floor_groups={n_zero_floor_groups} must be in [0, n_kv_heads={n_kv_heads}]")
            n_zero_floor = int(n_zero_floor_groups)

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.group_size = n_heads // n_kv_heads
        self.d_head = 128
        self.d_gate = d_gate
        self.rope_base = float(rope_base)
        self.max_gamma = max_gamma
        self.max_eps = max_eps
        self.n_zero_floor = n_zero_floor if clock_mode == "ema" else n_kv_heads
        self.n_vault_groups = 0 if clock_mode == "fox" else n_zero_floor
        self.clock_mode = clock_mode
        self.split_bf16 = split_bf16
        self.enable_jacobian: bool = bool(enable_jacobian)
        if isinstance(jacobian_eps, bool) or not (math.isfinite(float(jacobian_eps)) and float(jacobian_eps) > 0.0):
            raise ValueError(f"jacobian_eps must be finite and > 0, got {jacobian_eps!r}")
        if isinstance(jacobian_beta, bool) or not (math.isfinite(float(jacobian_beta)) and float(jacobian_beta) >= 0.0):
            raise ValueError(f"jacobian_beta must be finite and >= 0, got {jacobian_beta!r}")
        self.jacobian_eps: float = float(jacobian_eps)
        self.jacobian_beta: float = float(jacobian_beta)
        self.jacobian_ruler_zero: bool = bool(jacobian_ruler_zero)
        self.register_buffer("_jacobian_beta_buf", torch.tensor(float(jacobian_beta), dtype=torch.float32), persistent=False)
        j_mask = torch.ones(n_kv_heads, dtype=torch.float32)
        if self.jacobian_ruler_zero and n_kv_heads > 1:
            j_mask[-1] = 0.0
        self.register_buffer("_jacobian_group_mask", j_mask, persistent=False)
        self.vault_mscale: bool = False
        self.vault_orig_max_len: int = 4096
        self.vault_mscale_coeff: float = 0.1
        self.vault_mscale_power: float = 2.0

        self.qkv_dim = 124 * n_heads + 252 * n_kv_heads  # 124*Hq + 124*Hkv + 128*Hkv (0 dead weights)
        self.u_dim = (d_gate * n_kv_heads) if clock_mode == "ema" else n_kv_heads
        self.qkvu = nn.Linear(d_model, self.qkv_dim + self.u_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        if clock_mode == "ema":
            # Role-split multi-timescale EMA across KV groups:
            # hk < n_zero_floor: pure-novelty / near-NoPE long-horizon memory wire (eps_0 == 0, high gamma, ultra-gentle lam)
            # intermediate hk: multi-timescale discourse & state tracking (small learnable floor)
            # hk = H_kv - 1: uncapped syntactic/indentation ruler (init_eps = 0.85, low gamma, steeper local lam)
            init_gammas = (
                torch.linspace(max_gamma * 0.95, 0.25, steps=n_kv_heads) if n_kv_heads > 1 else torch.tensor([0.70])
            )
            g_scaled = (init_gammas / max_gamma).clamp(1e-3, 1.0 - 1e-3)
            self.gamma_logit = nn.Parameter(torch.log(g_scaled / (1.0 - g_scaled)))

            target_kappa = math.atanh(0.65)
            self.alpha = nn.Parameter(torch.full((n_kv_heads,), math.log(math.exp(target_kappa) - 1.0)))

            n_floored = n_kv_heads - self.n_zero_floor
            if n_floored == 0:
                self.register_parameter("eps_logit", None)
            else:
                if n_floored == 1:
                    raw_eps = torch.tensor([0.850 if n_kv_heads > 1 else 0.020])
                else:
                    discourse_eps = torch.logspace(math.log10(0.005), math.log10(0.040), steps=n_floored - 1)
                    raw_eps = torch.cat([discourse_eps, torch.tensor([0.850])], dim=0)
                init_eps = raw_eps * min(1.0, max_eps)
                e_scaled = (init_eps / max_eps).clamp(1e-4, 1.0 - 1e-4)
                self.eps_logit = nn.Parameter(torch.log(e_scaled / (1.0 - e_scaled)))
            self.register_parameter("gate_bias", None)
        elif clock_mode == "linear":
            # 1-float per KV group content-gated linear clock g_{t,k} = sigmoid(w_k^T x_t + b_k) (zero EMA recurrent state)
            self.register_parameter("gamma_logit", None)
            self.register_parameter("alpha", None)
            self.register_parameter("eps_logit", None)
            if n_kv_heads == 1:
                init_bias = torch.tensor([-4.5 if self.n_vault_groups >= 1 else 0.0])
            elif self.n_vault_groups >= n_kv_heads:
                init_bias = torch.linspace(-4.5, -3.5, steps=n_kv_heads)
            else:
                nv = self.n_vault_groups
                vault_b = (
                    torch.tensor([-4.5])
                    if nv == 1
                    else (torch.linspace(-4.5, -3.5, steps=nv) if nv > 1 else torch.empty(0))
                )
                n_mid = n_kv_heads - nv - 1
                mid_b = torch.linspace(-1.5, 0.0, steps=n_mid) if n_mid > 0 else torch.empty(0)
                init_bias = torch.cat([vault_b, mid_b, torch.tensor([2.0])], dim=0)
            self.gate_bias = nn.Parameter(init_bias)
        else:
            # Authentic Forgetting Transformer (Lin et al., 2025) GQA control: g_{t,k} = -log f_{t,k} = softplus(-(w_k^T x_t + b_k)), no RoPE
            self.register_parameter("gamma_logit", None)
            self.register_parameter("alpha", None)
            self.register_parameter("eps_logit", None)
            init_bias = torch.linspace(1.5, 6.5, steps=n_kv_heads) if n_kv_heads > 1 else torch.tensor([4.0])
            self.gate_bias = nn.Parameter(init_bias)

        if clock_mode == "fox":
            self.register_parameter("spiral_eta", None)
            self.register_buffer("ones_lambda", torch.ones(n_kv_heads, dtype=torch.float32), persistent=False)
        else:
            init_lams = (
                torch.logspace(math.log10(0.0005), math.log10(0.05), steps=n_kv_heads)
                if n_kv_heads > 1
                else torch.tensor([0.01])
            )
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))
            self.register_buffer("ones_lambda", None, persistent=False)

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        saved_inv_freq = None if self.inv_freq.is_meta else self.inv_freq.detach().clone()
        saved_jac_beta = None if self._jacobian_beta_buf.is_meta else self._jacobian_beta_buf.detach().clone()
        saved_jac_mask = None if self._jacobian_group_mask.is_meta else self._jacobian_group_mask.detach().clone()
        saved_ones = (
            None
            if (self.ones_lambda is None or self.ones_lambda.is_meta)
            else self.ones_lambda.detach().clone()
        )
        ret = super()._apply(*args, **kwargs)
        # Preserve exact fp32 mantissa across .bfloat16()/.half() casts while still following device moves
        if saved_inv_freq is not None and not self.inv_freq.is_meta:
            self.inv_freq = saved_inv_freq.to(device=self.inv_freq.device, dtype=torch.float32)
        else:
            self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        if saved_jac_beta is not None and not self._jacobian_beta_buf.is_meta:
            self._jacobian_beta_buf = saved_jac_beta.to(device=self._jacobian_beta_buf.device, dtype=torch.float32)
        else:
            self._jacobian_beta_buf = self._jacobian_beta_buf.to(dtype=torch.float32)
        if saved_jac_mask is not None and not self._jacobian_group_mask.is_meta:
            self._jacobian_group_mask = saved_jac_mask.to(device=self._jacobian_group_mask.device, dtype=torch.float32)
        else:
            self._jacobian_group_mask = self._jacobian_group_mask.to(dtype=torch.float32)
        if self.ones_lambda is not None:
            if saved_ones is not None and not self.ones_lambda.is_meta:
                self.ones_lambda = saved_ones.to(device=self.ones_lambda.device, dtype=torch.float32)
            else:
                self.ones_lambda = self.ones_lambda.to(dtype=torch.float32)
        return ret

    def get_gammas(self) -> Optional[torch.Tensor]:
        if self.gamma_logit is None:
            return None
        return self.max_gamma * torch.sigmoid(self.gamma_logit.float())

    def get_kappas(self) -> Optional[torch.Tensor]:
        if self.alpha is None:
            return None
        return F.softplus(self.alpha.float())

    def get_epsilons(self) -> torch.Tensor:
        if self.clock_mode != "ema" or self.eps_logit is None:
            dev = self.inv_freq.device
            return torch.zeros(self.n_kv_heads, device=dev, dtype=torch.float32)
        floored = self.max_eps * torch.sigmoid(self.eps_logit.float())
        if self.n_zero_floor > 0:
            zeros = torch.zeros(self.n_zero_floor, device=floored.device, dtype=floored.dtype)
            return torch.cat([zeros, floored], dim=0)
        return floored

    def get_lambdas(self) -> torch.Tensor:
        if self.clock_mode == "fox":
            assert self.ones_lambda is not None
            return self.ones_lambda.float()
        assert self.spiral_eta is not None
        return F.softplus(self.spiral_eta.float())

    def set_jacobian_beta(self, beta: float) -> None:
        """Set Jacobian dwell-measure weight `beta` in-place (zero `torch.compile` recompiles during warmup)."""
        if isinstance(beta, bool):
            raise ValueError(f"jacobian_beta must be finite and >= 0, got {beta!r}")
        bf = float(beta)
        if not (math.isfinite(bf) and bf >= 0.0):
            raise ValueError(f"jacobian_beta must be finite and >= 0, got {beta!r}")
        self.jacobian_beta = bf
        self._jacobian_beta_buf.fill_(bf)

    def set_per_group_inv_freq(self, inv_freq: torch.Tensor) -> None:
        """Register custom uniform `(64,)` or per-KV-group `(H_kv, 64)` `fp32` rotary frequencies persistently.

        Preserves custom carved frequencies across `state_dict()` save/reload and `.bfloat16()` casts.
        """
        if inv_freq.shape not in ((64,), (self.n_kv_heads, 64)):
            raise ValueError(f"inv_freq must have shape (64,) or ({self.n_kv_heads}, 64), got {tuple(inv_freq.shape)}")
        f_src = inv_freq.detach().to(dtype=torch.float32)
        if not f_src.is_meta:
            if not (torch.isfinite(f_src).all() and (f_src >= 0.0).all()):
                raise ValueError("inv_freq values must be finite and >= 0")
        target_dev = f_src.device if (self.inv_freq.is_meta and not f_src.is_meta) else self.inv_freq.device
        f_t = f_src.to(device=target_dev, dtype=torch.float32).contiguous()
        self.register_buffer("inv_freq", f_t, persistent=True)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        inv_key = prefix + "inv_freq"
        sd_for_super = state_dict
        if inv_key in state_dict:
            saved_f = state_dict[inv_key]
            orig_inv = self.inv_freq
            orig_persistent = "inv_freq" not in self._non_persistent_buffers_set
            if not isinstance(saved_f, torch.Tensor):
                error_msgs.append(f"Expected Tensor for {inv_key}, got {type(saved_f).__name__}")
                sd_for_super = dict(state_dict)
                if orig_persistent:
                    sd_for_super[inv_key] = orig_inv
                else:
                    sd_for_super.pop(inv_key, None)
            else:
                try:
                    self.set_per_group_inv_freq(saved_f)
                except ValueError as exc:
                    error_msgs.append(f"Invalid {inv_key} in state_dict: {exc}")
                    self.register_buffer("inv_freq", orig_inv, persistent=orig_persistent)
                    sd_for_super = dict(state_dict)
                    if orig_persistent:
                        sd_for_super[inv_key] = orig_inv
                    else:
                        sd_for_super.pop(inv_key, None)
                else:
                    # Pass the validated fp32 buffer so assign=True / bf16 checkpoints preserve fp32 precision
                    sd_for_super = dict(state_dict)
                    sd_for_super[inv_key] = self.inv_freq
        super()._load_from_state_dict(
            sd_for_super, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if not self.inv_freq.is_meta:
            self.inv_freq = self.inv_freq.to(dtype=torch.float32)

    def get_jacobian_betas(self) -> torch.Tensor:
        """Per-KV-group Jacobian strength `beta_k` (`0` on ruler group `H_kv - 1` when `jacobian_ruler_zero=True`)."""
        if not self.enable_jacobian or self.clock_mode == "fox":
            return torch.zeros(self.n_kv_heads, device=self.inv_freq.device, dtype=torch.float32)
        return self._jacobian_beta_buf.float() * self._jacobian_group_mask.float()

    def compute_jacobian_key_bias(self, g: torch.Tensor) -> torch.Tensor:
        """Compute exact zero-FLOP Riemannian key measure `b_{n,k} = beta_k * log(g_{n,k} + eps)` in fp32."""
        betas = self.get_jacobian_betas().view(1, self.n_kv_heads, 1)
        return betas * torch.log(g.float().clamp(min=0.0) + self.jacobian_eps)

    def set_vault_mscale(
        self,
        enabled: bool = True,
        orig_max_len: int = 4096,
        coeff: float = 0.1,
        power: float = 2.0,
    ) -> None:
        """Toggle causal per-position logit-temperature scaling on zero-floor vault rotary Q channels (`0:124`).

        Disabled (`False`) by default so training and standard inference remain bit-identical. When enabled at
        inference (`T > orig_max_len`), scales rotary Q channels `0:124` of vault KV group(s) `0 : n_vault_groups`
        at query position `m` by `(1 + coeff * ln(max(1, (m + 1) / orig_max_len)))^power` (YaRN-squared
        `power=2.0` default matching `bpe_124m.py`; pass `power=1.0` for Llama-4 unsquared linear log scaling),
        compensating `ln(T / L_orig)` softmax partition dilution without penalizing early KV-cache keys or
        altering Dekker decay channels `124:128`.
        """
        orig_i, coeff_f, power_f = _validate_vault_mscale_args(orig_max_len, coeff, power)
        self.vault_mscale = bool(enabled)
        self.vault_orig_max_len = orig_i
        self.vault_mscale_coeff = coeff_f
        self.vault_mscale_power = power_f

    def _apply_vault_query_mscale(
        self,
        q_128: torch.Tensor,
        start_pos: int,
        pos_tensor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.vault_mscale or self.clock_mode == "fox" or self.n_vault_groups <= 0:
            return q_128
        B, _, T, _ = q_128.shape
        orig = float(self.vault_orig_max_len)
        if T == 1 and pos_tensor is not None:
            pos_f = pos_tensor.to(device=q_128.device, dtype=torch.float32)
            pos_view = pos_f.view(B, 1, 1, 1) if (pos_f.numel() == B and B > 1) else pos_f.view(1, 1, 1, 1)
        else:
            if start_pos + T <= self.vault_orig_max_len:
                return q_128
            pos_view = torch.arange(start_pos, start_pos + T, device=q_128.device, dtype=torch.float32).view(1, 1, T, 1)
        scales = ((pos_view + 1.0) / orig).clamp(min=1.0)
        q_temp = (1.0 + float(self.vault_mscale_coeff) * torch.log(scales)).pow(float(self.vault_mscale_power))
        v_heads = self.n_vault_groups * self.group_size
        q_scaled = q_128.clone()
        q_scaled[:, :v_heads, :, :124] = (q_scaled[:, :v_heads, :, :124].float() * q_temp).to(q_128.dtype)
        return q_scaled

    def _compute_clock(
        self,
        u_raw: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = u_raw.shape
        Hk = self.n_kv_heads
        if self.clock_mode == "linear":
            assert self.gate_bias is not None
            logits = u_raw.transpose(1, 2).float() + self.gate_bias.float().view(1, Hk, 1)
            return torch.sigmoid(logits), None
        if self.clock_mode == "fox":
            assert self.gate_bias is not None
            logits = u_raw.transpose(1, 2).float() + self.gate_bias.float().view(1, Hk, 1)
            return F.softplus(-logits), None

        Dg = self.d_gate
        u = u_raw.view(B, T, Hk, Dg).transpose(1, 2)
        u_f = F.normalize(u.float(), p=2.0, dim=-1, eps=1e-8)
        gammas = self.get_gammas()
        assert gammas is not None

        use_tc = u_raw.is_cuda and (u_raw.dtype == torch.bfloat16 or torch.is_autocast_enabled())
        if prev_state is None:
            s_prev, last_state = chunked_gqa_ema_prev_scan(u_f, gammas, use_bf16_tc=use_tc)
        elif T == 1:
            g_step = gammas.view(1, Hk, 1)
            cur = prev_state.float()
            s_prev = cur.unsqueeze(2)
            last_state = g_step * cur + (1.0 - g_step) * u_f[:, :, 0, :]
        else:
            # Exact linear superposition: S_{t-1}(u; S_init) = S_{t-1}(u; 0) + gamma^t * S_init (zero Python loops)
            s_zero, last_zero = chunked_gqa_ema_prev_scan(u_f, gammas, use_bf16_tc=use_tc)
            t_idx = torch.arange(T, device=u_raw.device, dtype=torch.float32).view(1, 1, T, 1)
            log_g = torch.log(gammas.clamp(1e-7, 1.0 - 1e-7)).view(1, Hk, 1, 1)
            init_f = prev_state.float()
            s_prev = s_zero + torch.exp(log_g * t_idx) * init_f.unsqueeze(2)
            last_state = last_zero + torch.exp(log_g.squeeze(-1) * float(T)) * init_f

        s_norm = s_prev * torch.rsqrt(s_prev.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        novelty = (1.0 - (u_f * s_norm).sum(dim=-1)).clamp(min=0.0, max=2.0)
        kappas = self.get_kappas()
        assert kappas is not None
        tanh_v = torch.tanh(kappas.view(1, Hk, 1) * novelty)
        eps = self.get_epsilons().view(1, Hk, 1)
        g = eps + (1.0 - eps) * tanh_v
        return g, last_state

    def _evict_chunked_gqa_sdpa(
        self,
        q_128: torch.Tensor,
        k_128: torch.Tensor,
        v_128: torch.Tensor,
        g: torch.Tensor,
        evict_gate_threshold: float,
        evict_recent_window: int = 32,
        evict_ruler_window: Optional[int] = None,
        evict_sink_tokens: int = 1,
        q_block: int = 1024,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Physical post-hoc KV-eviction SDPA: drops past keys (`n <= m - W_recent`, `n >= sink`) where `g_{n,k} < tau`.

        Executes in query blocks of `q_block` tokens so `T = 16,384` eviction audits stay low-VRAM.
        """
        B, Hq, T, D = q_128.shape
        Hk = self.n_kv_heads
        G = self.group_size
        device = q_128.device
        tau = float(evict_gate_threshold)
        w_rec = max(1, int(evict_recent_window))
        if isinstance(evict_sink_tokens, bool) or int(evict_sink_tokens) < 0:
            raise ValueError(f"evict_sink_tokens must be a non-negative integer, got {evict_sink_tokens!r}")
        n_sink = min(T, int(evict_sink_tokens))
        has_ruler = bool(self.jacobian_ruler_zero and Hk > 1)

        # Per-KV-group key keep flag (B, Hk, T): initial sink tokens always kept; non-ruler keys kept if g >= tau
        keep_past = g.float() >= tau  # (B, Hk, T)
        keep_past[:, :, :n_sink] = True
        if has_ruler:
            keep_past[:, -1, :] = True  # ruler handled via optional sliding window

        k_idx = torch.arange(T, device=device).view(1, 1, 1, T)
        out_chunks: List[torch.Tensor] = []
        mem_kept_num = 0.0
        mem_causal_den = 0.0
        tot_kept_num = 0.0
        tot_causal_den = 0.0

        for q0 in range(0, T, q_block):
            q1 = min(T, q0 + q_block)
            q_idx = torch.arange(q0, q1, device=device).view(1, 1, q1 - q0, 1)
            causal = k_idx <= q_idx  # (1, 1, Qb, T)
            recent = k_idx > (q_idx - w_rec)  # (1, 1, Qb, T)
            mask_hk = causal & (keep_past.unsqueeze(2) | recent)  # (B, Hk, Qb, T)
            if has_ruler and evict_ruler_window is not None:
                w_rul = max(1, int(evict_ruler_window))
                rul_keep = causal & ((k_idx < n_sink) | (k_idx > (q_idx - w_rul)))
                mask_hk = mask_hk.clone()
                mask_hk[:, -1:, :, :] = rul_keep.expand(B, 1, q1 - q0, T)

            with torch.no_grad():
                c_cnt = float(causal.sum().item()) * B
                tot_causal_den += c_cnt * Hk
                tot_kept_num += float(mask_hk.sum().item())
                n_mem = (Hk - 1) if has_ruler else Hk
                mem_causal_den += c_cnt * n_mem
                mem_kept_num += float(mask_hk[:, :n_mem].sum().item())

            mask_hq = mask_hk.repeat_interleave(G, dim=1)
            out_chunks.append(_gqa_sdpa(q_128[:, :, q0:q1, :], k_128, v_128, is_causal=False, attn_mask=mask_hq))

        stats = {
            "kv_kept_frac_mem": mem_kept_num / max(mem_causal_den, 1.0),
            "kv_kept_frac_total": tot_kept_num / max(tot_causal_den, 1.0),
        }
        return torch.cat(out_chunks, dim=2), stats

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
        evict_gate_threshold: Optional[float] = None,
        evict_recent_window: int = 32,
        evict_ruler_window: Optional[int] = None,
        evict_sink_tokens: int = 1,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if self.split_bf16 and x.dtype == torch.float16:
            raise ValueError("Dekker 124+4 helical coordinates require bf16 or fp32 (fp16 overflows above 65,504).")
        B, T, _ = x.shape
        qkvu = self.qkvu(x)
        qkv_part, u_raw = qkvu.split([self.qkv_dim, self.u_dim], dim=-1)

        g, _ = self._compute_clock(u_raw, prev_state=None)
        clock = torch.cumsum(g, dim=-1)  # (B, H_kv, T) fp32
        lambdas = self.get_lambdas()
        is_rotary = self.clock_mode != "fox"
        eff_split = bool(self.split_bf16 and qkv_part.dtype == torch.bfloat16)

        if self.enable_jacobian and self.clock_mode != "fox":
            key_jac_bias = self.compute_jacobian_key_bias(g)
            q_128, k_128, v_128 = _gqa_qkvu_124_4_jac_fwd_op(
                qkv_part,
                clock,
                key_jac_bias,
                lambdas,
                self.inv_freq.float(),
                self.n_heads,
                self.n_kv_heads,
                eff_split,
                is_rotary,
            )
        else:
            q_128, k_128, v_128 = _gqa_qkvu_124_4_fwd_op(
                qkv_part, clock, lambdas, self.inv_freq.float(), self.n_heads, self.n_kv_heads, eff_split, is_rotary
            )
        if self.vault_mscale:
            q_128 = self._apply_vault_query_mscale(q_128, start_pos=0)
        evict_stats: Optional[Dict[str, float]] = None
        if evict_gate_threshold is not None:
            attn_out, evict_stats = self._evict_chunked_gqa_sdpa(
                q_128,
                k_128,
                v_128,
                g,
                evict_gate_threshold=evict_gate_threshold,
                evict_recent_window=evict_recent_window,
                evict_ruler_window=evict_ruler_window,
                evict_sink_tokens=evict_sink_tokens,
            )
        else:
            attn_out = _gqa_sdpa(q_128, k_128, v_128, is_causal=True)
        if is_rotary:
            out_btd = _gqa_out_rotary_128_fwd_op(attn_out, clock, self.inv_freq.float())
        else:
            out_btd = attn_out.transpose(1, 2).contiguous().view(B, T, self.d_model)

        diag: Optional[Dict[str, Any]] = None
        if return_diagnostics:
            diag = {"g": g.detach(), "clock": clock.detach(), "eps": self.get_epsilons().detach()}
            if evict_stats is not None:
                diag.update(evict_stats)
        return self.o_proj(out_btd), diag

    def forward_with_kv_cache(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
        ema_state: Optional[torch.Tensor],
        cum_clock: torch.Tensor,
        pos_tensor: Optional[torch.Tensor] = None,
        fixed_kv_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Prefill (`T > 1`) or single-kernel fused `T == 1` autoregressive decode (mutates cache/state in-place)."""
        if self.split_bf16 and x.dtype == torch.float16:
            raise ValueError("Dekker 124+4 helical coordinates require bf16 or fp32 (fp16 overflows above 65,504).")
        B, T, _ = x.shape
        max_cache_len = _validate_kv_cache_bounds(k_cache, v_cache, B, T, start_pos, pos_tensor, fixed_kv_len)
        qkvu = self.qkvu(x)
        is_fox = self.clock_mode == "fox"
        is_linear = self.clock_mode == "linear"
        is_rotary = not is_fox

        if T == 1 and HAS_TRITON and x.is_cuda:
            assert cum_clock.is_contiguous(), "cum_clock must be contiguous"
            if not (is_linear or is_fox):
                assert ema_state is not None and ema_state.is_contiguous(), "ema_state must be contiguous"
            assert k_cache.stride() == v_cache.stride() and k_cache.stride(-1) == 1, "k_cache/v_cache must share contiguous last-dim strides"
            qkvu_c = qkvu.contiguous()
            if pos_tensor is not None:
                is_capturing = torch.cuda.is_current_stream_capturing()
                if pos_tensor.device != x.device and is_capturing:
                    raise ValueError("pos_tensor must already reside on CUDA device during CUDA stream capture.")
                if fixed_kv_len is None and not is_capturing:
                    p_min = int(pos_tensor.min().item())
                    p_max = int(pos_tensor.max().item())
                    if p_min < 0 or p_max >= max_cache_len:
                        raise ValueError(
                            f"pos_tensor values [{p_min}, {p_max}] out of bounds for max_seq_len={max_cache_len}"
                        )
                pos_dev = pos_tensor.to(device=x.device, dtype=torch.int64).contiguous()
            else:
                pos_dev = torch.tensor([start_pos], device=x.device, dtype=torch.int64)
            per_batch_pos = pos_dev.numel() == B and B > 1
            eff_split = bool(self.split_bf16 and qkvu_c.dtype == torch.bfloat16)
            q_out = torch.empty((B, self.n_heads, 1, 128), device=x.device, dtype=qkvu_c.dtype)
            step_clock = torch.empty((B, self.n_kv_heads, 1), device=x.device, dtype=torch.float32)
            ema_ptr = cum_clock if (is_linear or is_fox) else ema_state
            gam_or_bias_ptr = self.gate_bias if (is_linear or is_fox) else self.gamma_logit
            eta_or_dummy_ptr = self.ones_lambda if is_fox else self.spiral_eta
            alpha_ptr = eta_or_dummy_ptr if (is_linear or is_fox) else self.alpha
            eps_ptr = self.eps_logit if (self.clock_mode == "ema" and self.eps_logit is not None) else eta_or_dummy_ptr
            use_jac = bool(self.enable_jacobian and not is_fox)
            jac_betas_dev = self.get_jacobian_betas().contiguous() if use_jac else eta_or_dummy_ptr
            f_c = self.inv_freq.contiguous()
            _gqa_decode_step_124_4_kernel[(B, self.n_kv_heads)](
                qkvu_c,
                ema_ptr,
                cum_clock,
                step_clock,
                gam_or_bias_ptr,
                alpha_ptr,
                eps_ptr,
                eta_or_dummy_ptr,
                f_c,
                pos_dev,
                q_out,
                k_cache,
                v_cache,
                qkvu_c.stride(0),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                max_cache_len,
                H_KV=self.n_kv_heads,
                G=self.group_size,
                D_G=1 if (is_linear or is_fox) else self.d_gate,
                N_ZERO_FLOOR=self.n_zero_floor,
                LINEAR_CLOCK=is_linear,
                FOX_CLOCK=is_fox,
                PER_BATCH_POS=per_batch_pos,
                max_gamma=float(self.max_gamma),
                max_eps=float(self.max_eps),
                scale_q=Q_SCALE_124_TO_128,
                s_bf16=S_BF16_ANCHOR,
                z_scale=Z_SCALE_128,
                SPLIT_BF16=eff_split,
                JAC_BETA_ptr=jac_betas_dev,
                jac_eps=float(self.jacobian_eps),
                USE_JACOBIAN=use_jac,
                STRIDE_F_H=_triton_inv_freq_stride_h(f_c, self.n_kv_heads),
            )
            if self.vault_mscale:
                q_out = self._apply_vault_query_mscale(
                    q_out, start_pos=start_pos, pos_tensor=pos_dev if pos_tensor is not None else None
                )
            attn_out = _gqa_kv_decode_sdpa(
                q_out, k_cache, v_cache, start_pos, pos_dev if pos_tensor is not None else None, fixed_kv_len
            )
            if is_rotary:
                out_btd = _gqa_out_rotary_128_fwd_op(attn_out, step_clock, self.inv_freq.float())
            else:
                out_btd = attn_out.transpose(1, 2).contiguous().view(B, 1, self.d_model)
            return self.o_proj(out_btd)

        # Prefill (T >= 1) or CPU fallback: validate any pos_tensor slots BEFORE mutating ema_state / cum_clock / k_cache
        per_batch_write: Optional[List[int]] = None
        write_pos = start_pos
        if T == 1 and pos_tensor is not None:
            if pos_tensor.numel() == B and B > 1:
                pos_flat = pos_tensor.reshape(-1)
                per_batch_write = [int(pos_flat[bi].item()) for bi in range(B)]
                for bi, pi in enumerate(per_batch_write):
                    if not (0 <= pi < max_cache_len):
                        raise ValueError(f"pos_tensor[{bi}]={pi} out of bounds for max_seq_len={max_cache_len}")
            else:
                write_pos = int(pos_tensor.item())
                if not (0 <= write_pos < max_cache_len):
                    raise ValueError(
                        f"KV-cache write range [{write_pos}, {write_pos + 1}) exceeds max_seq_len={max_cache_len}"
                    )

        end_pos = start_pos + T
        qkv_part, u_raw = qkvu.split([self.qkv_dim, self.u_dim], dim=-1)
        g, new_ema = self._compute_clock(u_raw, prev_state=None if (start_pos == 0 and T > 1) else ema_state)
        clock_step = cum_clock.unsqueeze(-1) + torch.cumsum(g, dim=-1)
        if new_ema is not None and ema_state is not None:
            ema_state.copy_(new_ema)
        cum_clock.copy_(clock_step[:, :, -1])

        eff_split = bool(self.split_bf16 and qkv_part.dtype == torch.bfloat16)
        if self.enable_jacobian and not is_fox:
            key_jac_bias = self.compute_jacobian_key_bias(g)
            q_128, k_128, v_128 = _gqa_qkvu_124_4_jac_fwd_op(
                qkv_part,
                clock_step,
                key_jac_bias,
                self.get_lambdas(),
                self.inv_freq.float(),
                self.n_heads,
                self.n_kv_heads,
                eff_split,
                is_rotary,
            )
        else:
            q_128, k_128, v_128 = _gqa_qkvu_124_4_fwd_op(
                qkv_part, clock_step, self.get_lambdas(), self.inv_freq.float(), self.n_heads, self.n_kv_heads, eff_split, is_rotary
            )
        if per_batch_write is not None:
            for bi, pi in enumerate(per_batch_write):
                k_cache[bi, :, pi : pi + 1, :] = k_128[bi]
                v_cache[bi, :, pi : pi + 1, :] = v_128[bi]
        else:
            k_cache[:, :, write_pos : write_pos + T, :] = k_128
            v_cache[:, :, write_pos : write_pos + T, :] = v_128

        if start_pos == 0 and T > 1:
            q_eff = self._apply_vault_query_mscale(q_128, start_pos=0) if self.vault_mscale else q_128
            attn_out = _gqa_sdpa(q_eff, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=True)
        elif T == 1:
            q_eff = (
                self._apply_vault_query_mscale(q_128, start_pos=start_pos, pos_tensor=pos_tensor)
                if self.vault_mscale
                else q_128
            )
            attn_out = _gqa_kv_decode_sdpa(q_eff, k_cache, v_cache, start_pos, pos_tensor, fixed_kv_len)
        else:
            q_eff = self._apply_vault_query_mscale(q_128, start_pos=start_pos) if self.vault_mscale else q_128
            q_idx = torch.arange(start_pos, end_pos, device=x.device).view(T, 1)
            k_idx = torch.arange(0, end_pos, device=x.device).view(1, end_pos)
            attn_out = _gqa_sdpa(
                q_eff, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=False, attn_mask=(k_idx <= q_idx)
            )
        if is_rotary:
            out_btd = _gqa_out_rotary_128_fwd_op(attn_out, clock_step, self.inv_freq.float())
        else:
            out_btd = attn_out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.o_proj(out_btd)


class StandardRoPEGQA(nn.Module):
    """Matched fused-Triton `d_head = 128` Grouped-Query Attention baseline for fair 1.3B–70B benchmarks."""

    def __init__(
        self,
        d_model: int = 2048,
        n_heads: int = 16,
        n_kv_heads: int = 4,
        rope_base: float = 500_000.0,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and d_model // n_heads == 128 and n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.group_size = n_heads // n_kv_heads
        self.d_head = 128
        self.use_rope = bool(use_rope)
        self.nope_mscale: bool = False
        self.nope_orig_max_len: int = 4096
        self.nope_mscale_beta: float = 0.1

        self.qkv_dim = 128 * (n_heads + 2 * n_kv_heads)
        self.qkv = nn.Linear(d_model, self.qkv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, *args: Any, **kwargs: Any) -> Any:
        saved_inv_freq = None if self.inv_freq.is_meta else self.inv_freq.detach().clone()
        ret = super()._apply(*args, **kwargs)
        if saved_inv_freq is not None and not self.inv_freq.is_meta:
            self.inv_freq = saved_inv_freq.to(device=self.inv_freq.device, dtype=torch.float32)
        else:
            self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        return ret

    def set_nope_mscale(self, enabled: bool = True, orig_max_len: int = 4096, beta: float = 0.1) -> None:
        """Enable or disable optional Llama-4-style causal query temperature scaling on NoPE attention."""
        if int(orig_max_len) < 1:
            raise ValueError(f"orig_max_len must be >= 1, got {orig_max_len}")
        self.nope_mscale = bool(enabled)
        self.nope_orig_max_len = int(orig_max_len)
        self.nope_mscale_beta = float(beta)

    def _apply_nope_mscale(
        self,
        q: torch.Tensor,
        start_pos: int,
        pos_tensor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.nope_mscale or self.use_rope:
            return q
        B, _, T, _ = q.shape
        orig = float(self.nope_orig_max_len)
        if T == 1 and pos_tensor is not None:
            pos_f = pos_tensor.to(device=q.device, dtype=torch.float32)
            pos_view = pos_f.view(B, 1, 1, 1) if (pos_f.numel() == B and B > 1) else pos_f.view(1, 1, 1, 1)
        else:
            if start_pos + T <= self.nope_orig_max_len:
                return q
            pos_view = torch.arange(start_pos, start_pos + T, device=q.device, dtype=torch.float32).view(1, 1, T, 1)
        pos_safe = pos_view.clamp(min=0.0)
        q_temp = 1.0 + float(self.nope_mscale_beta) * torch.log(torch.floor(pos_safe / orig) + 1.0)
        return (q.float() * q_temp).to(q.dtype)

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        if self.use_rope:
            q, k, v = _std_gqa_rope_128_fwd_op(self.qkv(x), self.inv_freq.float(), self.n_heads, self.n_kv_heads)
        else:
            q_r, k_r, v_r = self.qkv(x).split([128 * self.n_heads, 128 * self.n_kv_heads, 128 * self.n_kv_heads], dim=-1)
            q = self._apply_nope_mscale(q_r.view(B, T, self.n_heads, 128).transpose(1, 2), 0)
            k = k_r.view(B, T, self.n_kv_heads, 128).transpose(1, 2)
            v = v_r.view(B, T, self.n_kv_heads, 128).transpose(1, 2)
        attn_out = _gqa_sdpa(q, k, v, is_causal=True)
        return self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, D)), None

    def forward_with_kv_cache(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
        ema_state: Optional[torch.Tensor] = None,
        cum_clock: Optional[torch.Tensor] = None,
        pos_tensor: Optional[torch.Tensor] = None,
        fixed_kv_len: Optional[int] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        max_cache_len = _validate_kv_cache_bounds(k_cache, v_cache, B, T, start_pos, pos_tensor, fixed_kv_len)
        qkv = self.qkv(x)
        if T == 1 and HAS_TRITON and x.is_cuda:
            assert k_cache.stride() == v_cache.stride() and k_cache.stride(-1) == 1, "k_cache/v_cache must share contiguous last-dim strides"
            qkv_c = qkv.contiguous()
            if pos_tensor is not None:
                is_capturing = torch.cuda.is_current_stream_capturing()
                if pos_tensor.device != x.device and is_capturing:
                    raise ValueError("pos_tensor must already reside on CUDA device during CUDA stream capture.")
                if fixed_kv_len is None and not is_capturing:
                    p_min = int(pos_tensor.min().item())
                    p_max = int(pos_tensor.max().item())
                    if p_min < 0 or p_max >= max_cache_len:
                        raise ValueError(
                            f"pos_tensor values [{p_min}, {p_max}] out of bounds for max_seq_len={max_cache_len}"
                        )
                pos_dev = pos_tensor.to(device=x.device, dtype=torch.int64).contiguous()
            else:
                pos_dev = torch.tensor([start_pos], device=x.device, dtype=torch.int64)
            per_batch_pos = pos_dev.numel() == B and B > 1
            q_out = torch.empty((B, self.n_heads, 1, 128), device=x.device, dtype=qkv_c.dtype)
            _std_gqa_decode_step_128_kernel[(B, self.n_kv_heads)](
                qkv_c,
                self.inv_freq,
                pos_dev,
                q_out,
                k_cache,
                v_cache,
                qkv_c.stride(0),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                max_cache_len,
                H_KV=self.n_kv_heads,
                G=self.group_size,
                PER_BATCH_POS=per_batch_pos,
                USE_ROPE=self.use_rope,
            )
            if not self.use_rope and self.nope_mscale:
                q_out = self._apply_nope_mscale(q_out, start_pos, pos_tensor=pos_dev)
            attn_out = _gqa_kv_decode_sdpa(
                q_out, k_cache, v_cache, start_pos, pos_dev if pos_tensor is not None else None, fixed_kv_len
            )
            return self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, 1, D))

        per_batch_write: Optional[List[int]] = None
        write_pos = start_pos
        if T == 1 and pos_tensor is not None:
            if pos_tensor.numel() == B and B > 1:
                pos_flat = pos_tensor.reshape(-1)
                per_batch_write = [int(pos_flat[bi].item()) for bi in range(B)]
                for bi, pi in enumerate(per_batch_write):
                    if not (0 <= pi < max_cache_len):
                        raise ValueError(f"pos_tensor[{bi}]={pi} out of bounds for max_seq_len={max_cache_len}")
            else:
                write_pos = int(pos_tensor.item())
                if not (0 <= write_pos < max_cache_len):
                    raise ValueError(
                        f"KV-cache write range [{write_pos}, {write_pos + 1}) exceeds max_seq_len={max_cache_len}"
                    )

        end_pos = start_pos + T
        q_r, k_r, v_r = qkv.split([128 * self.n_heads, 128 * self.n_kv_heads, 128 * self.n_kv_heads], dim=-1)
        if self.use_rope:
            if T == 1 and pos_tensor is not None and pos_tensor.numel() == B and B > 1:
                pos = pos_tensor.to(device=x.device, dtype=torch.float32).view(B, 1, 1, 1)
            elif T == 1 and pos_tensor is not None:
                pos = pos_tensor.to(device=x.device, dtype=torch.float32).view(1, 1, 1, 1)
            else:
                pos = torch.arange(start_pos, end_pos, device=x.device, dtype=torch.float32).view(1, 1, T, 1)
            phi = pos * self.inv_freq.float().view(1, 1, 1, 64)
            cos_p, sin_p = torch.cos(phi), torch.sin(phi)
            qf = q_r.view(B, T, self.n_heads, 64, 2).permute(0, 2, 1, 3, 4).float()
            kf = k_r.view(B, T, self.n_kv_heads, 64, 2).permute(0, 2, 1, 3, 4).float()
            q_rot = torch.stack([qf[..., 0] * cos_p - qf[..., 1] * sin_p, qf[..., 0] * sin_p + qf[..., 1] * cos_p], dim=-1).flatten(-2).to(qkv.dtype)
            k_rot = torch.stack([kf[..., 0] * cos_p - kf[..., 1] * sin_p, kf[..., 0] * sin_p + kf[..., 1] * cos_p], dim=-1).flatten(-2).to(qkv.dtype)
        else:
            q_rot = self._apply_nope_mscale(
                q_r.view(B, T, self.n_heads, 128).transpose(1, 2), start_pos, pos_tensor=pos_tensor
            )
            k_rot = k_r.view(B, T, self.n_kv_heads, 128).transpose(1, 2)
        v_t = v_r.view(B, T, self.n_kv_heads, 128).transpose(1, 2)
        if per_batch_write is not None:
            for bi, pi in enumerate(per_batch_write):
                k_cache[bi, :, pi : pi + 1, :] = k_rot[bi]
                v_cache[bi, :, pi : pi + 1, :] = v_t[bi]
        else:
            k_cache[:, :, write_pos : write_pos + T, :] = k_rot
            v_cache[:, :, write_pos : write_pos + T, :] = v_t
        if start_pos == 0 and T > 1:
            attn_out = _gqa_sdpa(q_rot, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=True)
        elif T == 1:
            attn_out = _gqa_kv_decode_sdpa(q_rot, k_cache, v_cache, start_pos, pos_tensor, fixed_kv_len)
        else:
            q_idx = torch.arange(start_pos, end_pos, device=x.device).view(T, 1)
            k_idx = torch.arange(0, end_pos, device=x.device).view(1, end_pos)
            attn_out = _gqa_sdpa(
                q_rot, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=False, attn_mask=(k_idx <= q_idx)
            )
        return self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))


# ---------------------------------------------------------------------------
# 5. Full Llama-3-Style 1.3B GQA SwiGLU Backbone (`GQAScaleTransformer`)
# ---------------------------------------------------------------------------


class GQARMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def resolve_gqa_layer_arm(arm: str, layer_idx: int, n_layers: Optional[int] = None) -> str:
    if arm == "irope_3to1_gqa":
        is_nope = ((layer_idx + 1) % 4 == 0) or (n_layers is not None and n_layers < 4 and layer_idx == n_layers - 1)
        return "standard_gqa_nope" if is_nope else "standard_gqa_rope"
    if arm == "split_ema2_linear_gqa":
        return "helical_gqa_v21" if layer_idx < 2 else "linear_gqa_v21"
    return arm


class GQASwiGLUBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        arm: str,
        d_gate: int,
        rope_base: float,
        enable_jacobian: bool = False,
        jacobian_eps: float = 1e-4,
        jacobian_beta: float = 1.0,
        jacobian_ruler_zero: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = GQARMSNorm(d_model)
        if arm == "helical_gqa_v21":
            self.attn: nn.Module = HelicalStateGatedGQA(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                d_gate=d_gate,
                rope_base=rope_base,
                clock_mode="ema",
                enable_jacobian=enable_jacobian,
                jacobian_eps=jacobian_eps,
                jacobian_beta=jacobian_beta,
                jacobian_ruler_zero=jacobian_ruler_zero,
            )
        elif arm == "linear_gqa_v21":
            self.attn = HelicalStateGatedGQA(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                d_gate=d_gate,
                rope_base=rope_base,
                clock_mode="linear",
                enable_jacobian=enable_jacobian,
                jacobian_eps=jacobian_eps,
                jacobian_beta=jacobian_beta,
                jacobian_ruler_zero=jacobian_ruler_zero,
            )
        elif arm == "fox_dekker_gqa":
            self.attn = HelicalStateGatedGQA(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                d_gate=d_gate,
                rope_base=rope_base,
                clock_mode="fox",
            )
        elif arm == "standard_gqa_rope":
            self.attn = StandardRoPEGQA(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, rope_base=rope_base, use_rope=True)
        elif arm == "standard_gqa_nope":
            self.attn = StandardRoPEGQA(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, rope_base=rope_base, use_rope=False)
        else:
            raise ValueError(f"Unknown GQA arm: {arm!r}")
        self.norm2 = GQARMSNorm(d_model)
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
        evict_gate_threshold: Optional[float] = None,
        evict_recent_window: int = 32,
        evict_ruler_window: Optional[int] = None,
        evict_sink_tokens: int = 1,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if isinstance(self.attn, HelicalStateGatedGQA) and evict_gate_threshold is not None:
            a_out, diag = self.attn(
                self.norm1(x),
                return_diagnostics=return_diagnostics,
                evict_gate_threshold=evict_gate_threshold,
                evict_recent_window=evict_recent_window,
                evict_ruler_window=evict_ruler_window,
                evict_sink_tokens=evict_sink_tokens,
            )
        else:
            a_out, diag = self.attn(self.norm1(x), return_diagnostics=return_diagnostics)
        x = x + a_out
        gu = self.gate_up(self.norm2(x))
        g_part, u_part = gu.chunk(2, dim=-1)
        x = x + self.down(F.silu(g_part) * u_part)
        return x, diag


@dataclass
class GQAScaleConfig:
    """Default config matches a 1.3B Llama-3-style GQA Transformer (`24L, d=2048, H_q=16, H_kv=4, d_head=128`)."""

    vocab_size: int = 50304
    d_model: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 4
    n_layers: int = 24
    base_d_ff: int = 5504
    d_gate: int = 32
    rope_base: float = 500_000.0
    param_match: bool = True
    enable_jacobian: bool = False
    jacobian_eps: float = 1e-4
    jacobian_beta: float = 1.0
    jacobian_ruler_zero: bool = True


def _gqa_layer_param_deltas(cfg: GQAScaleConfig, arm: str) -> int:
    p_std = sum(p.numel() for p in StandardRoPEGQA(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.rope_base).parameters())
    p_ema = sum(
        p.numel()
        for p in HelicalStateGatedGQA(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_gate, cfg.rope_base, clock_mode="ema"
        ).parameters()
    )
    p_lin = sum(
        p.numel()
        for p in HelicalStateGatedGQA(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_gate, cfg.rope_base, clock_mode="linear"
        ).parameters()
    )
    p_fox = sum(
        p.numel()
        for p in HelicalStateGatedGQA(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_gate, cfg.rope_base, clock_mode="fox"
        ).parameters()
    )
    total_diff = 0
    for li in range(cfg.n_layers):
        l_arm = resolve_gqa_layer_arm(arm, li, n_layers=cfg.n_layers)
        if l_arm == "helical_gqa_v21":
            total_diff += p_ema - p_std
        elif l_arm == "linear_gqa_v21":
            total_diff += p_lin - p_std
        elif l_arm == "fox_dekker_gqa":
            total_diff += p_fox - p_std
        elif l_arm not in ("standard_gqa_rope", "standard_gqa_nope"):
            raise ValueError(f"Unknown GQA layer arm: {l_arm!r}")
    return total_diff


def compute_gqa_matched_layer_dffs(cfg: GQAScaleConfig, arm: str, align: int = 16) -> List[int]:
    """Compute per-layer TensorCore-aligned (`d_ff % align == 0`) SwiGLU widths matching `standard_gqa_rope` params.

    When `cfg.base_d_ff` is divisible by `align` (default 16 = 32-byte `bf16` Hopper `wgmma` / TPU MXU alignment),
    distributes integer multiples of `align` across the `n_layers` blocks (`q * align` and `(q + 1) * align`) so
    every single MLP GEMM stays strictly aligned while holding total parameter parity within `<= 0.5 * align * 3 * d_model`
    (`< 0.007%` at 350M, `< 0.0042%` at 1.2B, and bit-for-bit identical `5488` across all 24 layers on 1.2B `helical_gqa_v21`).
    """
    n_layers = max(1, cfg.n_layers)
    if not cfg.param_match or arm in ("standard_gqa_rope", "standard_gqa_nope", "irope_3to1_gqa"):
        return [cfg.base_d_ff] * n_layers
    total_diff = _gqa_layer_param_deltas(cfg, arm)
    eff_align = align if (align > 1 and cfg.base_d_ff % align == 0) else 1
    # Across all n_layers, SwiGLU has sum_l (3 * d_model * d_ff_l) parameters.
    target_total_ff = (n_layers * cfg.base_d_ff) - (total_diff / (3.0 * cfg.d_model))
    min_blocks = n_layers * max(1, 64 // eff_align)
    total_blocks = max(min_blocks, round(target_total_ff / float(eff_align)))
    q, r = divmod(total_blocks, n_layers)
    hi = (q + 1) * eff_align
    lo = q * eff_align
    return [hi if li < r else lo for li in range(n_layers)]


def compute_gqa_matched_dff(cfg: GQAScaleConfig, arm: str, align: int = 16) -> int:
    """Nominal TensorCore-aligned (`mod 16 == 0`) SwiGLU `d_ff` for `arm`."""
    if not cfg.param_match or arm in ("standard_gqa_rope", "standard_gqa_nope", "irope_3to1_gqa"):
        return cfg.base_d_ff
    layer_dffs = compute_gqa_matched_layer_dffs(cfg, arm, align=align)
    eff_align = align if (align > 1 and cfg.base_d_ff % align == 0) else 1
    mean_ff = sum(layer_dffs) / float(len(layer_dffs))
    return max(64, round(mean_ff / float(eff_align)) * eff_align)


class GQAScaleTransformer(nn.Module):
    """Llama-3-style GQA SwiGLU Transformer (`350M` / `1.3B` / `7B`) with immutable KV-cache decoding."""

    def __init__(self, cfg: GQAScaleConfig, arm: str = "helical_gqa_v21") -> None:
        super().__init__()
        self.cfg = cfg
        self.arm = arm
        self.layer_dffs = compute_gqa_matched_layer_dffs(cfg, arm)
        self.d_ff = compute_gqa_matched_dff(cfg, arm)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                GQASwiGLUBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    d_ff=self.layer_dffs[li],
                    arm=resolve_gqa_layer_arm(arm, li, n_layers=cfg.n_layers),
                    d_gate=cfg.d_gate,
                    rope_base=cfg.rope_base,
                    enable_jacobian=cfg.enable_jacobian,
                    jacobian_eps=cfg.jacobian_eps,
                    jacobian_beta=cfg.jacobian_beta,
                    jacobian_ruler_zero=cfg.jacobian_ruler_zero,
                )
                for li in range(cfg.n_layers)
            ]
        )
        self.final_norm = GQARMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        res_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for blk in self.blocks:
            if isinstance(blk.attn, HelicalStateGatedGQA):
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
        orig_max_len: int = 4096,
        coeff: float = 0.1,
        power: float = 2.0,
    ) -> None:
        """Enable or disable inference-time causal `vault_mscale` across all `HelicalStateGatedGQA` blocks."""
        orig_i, coeff_f, power_f = _validate_vault_mscale_args(orig_max_len, coeff, power)
        for blk in self.blocks:
            if isinstance(blk.attn, HelicalStateGatedGQA):
                blk.attn.set_vault_mscale(enabled=enabled, orig_max_len=orig_i, coeff=coeff_f, power=power_f)

    def set_jacobian_beta(self, beta: float) -> None:
        """Set Jacobian dwell-measure weight `beta` across all `HelicalStateGatedGQA` blocks (e.g., linear warmup)."""
        if isinstance(beta, bool):
            raise ValueError(f"jacobian_beta must be finite and >= 0, got {beta!r}")
        bf = float(beta)
        if not (math.isfinite(bf) and bf >= 0.0):
            raise ValueError(f"jacobian_beta must be finite and >= 0, got {beta!r}")
        self.cfg.jacobian_beta = bf
        for blk in self.blocks:
            if isinstance(blk.attn, HelicalStateGatedGQA):
                blk.attn.set_jacobian_beta(bf)

    def set_nope_mscale(self, enabled: bool = True, orig_max_len: int = 4096, beta: float = 0.1) -> None:
        """Enable or disable optional Llama-4-style causal `nope_mscale` on `standard_gqa_nope` blocks."""
        if int(orig_max_len) < 1:
            raise ValueError(f"orig_max_len must be >= 1, got {orig_max_len}")
        for blk in self.blocks:
            if isinstance(blk.attn, StandardRoPEGQA) and not blk.attn.use_rope:
                blk.attn.set_nope_mscale(enabled=enabled, orig_max_len=orig_max_len, beta=beta)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
        evict_gate_threshold: Optional[float] = None,
        evict_recent_window: int = 32,
        evict_ruler_window: Optional[int] = None,
        evict_sink_tokens: int = 1,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, torch.Tensor]]]]:
        x = self.tok_emb(idx)
        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_diagnostics else None
        for blk in self.blocks:
            x, d = blk(
                x,
                return_diagnostics=return_diagnostics,
                evict_gate_threshold=evict_gate_threshold,
                evict_recent_window=evict_recent_window,
                evict_ruler_window=evict_ruler_window,
                evict_sink_tokens=evict_sink_tokens,
            )
            if diags is not None and d is not None:
                diags.append(d)
        x = self.final_norm(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss, diags
        return self.lm_head(x[:, -1:, :]), None, diags

    def init_kv_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[str, Any]:
        L = self.cfg.n_layers
        Hk = self.cfg.n_kv_heads
        Dg = self.cfg.d_gate
        return {
            "k": [torch.zeros((batch_size, Hk, max_seq_len, 128), device=device, dtype=dtype) for _ in range(L)],
            "v": [torch.zeros((batch_size, Hk, max_seq_len, 128), device=device, dtype=dtype) for _ in range(L)],
            "ema": [
                torch.zeros((batch_size, Hk, Dg), device=device, dtype=torch.float32)
                if (isinstance(blk.attn, HelicalStateGatedGQA) and blk.attn.clock_mode == "ema")
                else None
                for blk in self.blocks
            ],
            "clock": [
                torch.zeros((batch_size, Hk), device=device, dtype=torch.float32)
                if isinstance(blk.attn, HelicalStateGatedGQA)
                else None
                for blk in self.blocks
            ],
            "pos": 0,
        }

    def forward_with_kv_cache(
        self,
        idx: torch.Tensor,
        cache: Dict[str, Any],
        return_all_logits: bool = False,
        pos_tensor: Optional[torch.Tensor] = None,
        fixed_kv_len: Optional[int] = None,
    ) -> torch.Tensor:
        start_pos = int(cache["pos"])
        x = self.tok_emb(idx)
        for li, blk in enumerate(self.blocks):
            a_out = blk.attn.forward_with_kv_cache(
                blk.norm1(x),
                k_cache=cache["k"][li],
                v_cache=cache["v"][li],
                start_pos=start_pos,
                ema_state=cache["ema"][li],
                cum_clock=cache["clock"][li],
                pos_tensor=pos_tensor,
                fixed_kv_len=fixed_kv_len,
            )
            x = x + a_out
            gu = blk.gate_up(blk.norm2(x))
            g_part, u_part = gu.chunk(2, dim=-1)
            x = x + blk.down(F.silu(g_part) * u_part)
        if pos_tensor is None:
            cache["pos"] = start_pos + idx.shape[1]
        x = self.final_norm(x)
        return self.lm_head(x) if return_all_logits else self.lm_head(x[:, -1:, :])
