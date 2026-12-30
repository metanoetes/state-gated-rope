"""v0.6.4 Surgical Closure Suite on Modal H100 (~$3.30, 3x H100 Parallel, ~25 min).

Executes the exact 3-job surgical hybrid recommended by independent review and strategy audit:

1. **Job 1 (`B1`, ~$0.30, ~5 min, H100 #1) — Zero-Adaptation `16k` Distant-Prefix Utilization + Live H100 FA3 2-ch vs 4-ch Dekker Audit:**
   - **B1a (`results/v064_prefix_utilization_16k.json`):** Evaluates persisted unprobed `124M` checkpoints on the exact
     `n = 64` `16k`-token FineWeb-Edu documents across 4 conditions holding the final `1,024`-token local prefix &
     `1,024`-token target suffix identical: `intact_16k`, `mismatched_prefix_16k` (same `T=16,384`, zero position reset),
     `truncated_2k` (position-reset control), and `truncated_1k`. Stratifies target tokens into `all_target`,
     `distant_only_unigram`, `distant_only_rare_unigram`, `distant_only_bigram` (pure zero-shot long-range induction),
     and `local_or_novel`, with paired per-document `mean Δ ± SE` and two-sided Student-`t` `p`-values.
   - **B1b (`results/v064_dekker_2ch_vs_4ch_h100.json`):** Tests Reviewer §5A's 2-channel key-only Dekker packing
     (`Q=[s, s], K=[+z_hi, +z_lo]`) vs. 4-channel centered Dekker (`Q=[-z_hi, s, -z_lo, s], K=[s, +z_hi, s, +z_lo]`) vs.
     2-channel single-`bf16` centered packing inside **live H100 `bf16` FlashAttention-3 (`F.scaled_dot_product_attention`)**
     forward AND backward against exact `fp64` attention across `λ C_T ∈ [10, 1e6]` at `T = 4,096` (`D = 128`), plus
     live `T = 65,536` (`64k`) FA3 fwd+bwd timing, VRAM, and exact `fp64` tail-block output accuracy.
   - **B1c:** Verifies live H100 Triton vs. PyTorch fwd/bwd parity for the new QK-only Dekker custom op.

2. **Job 2 (`B2`, ~$1.50, ~20 min, H100 #2) — Speed-Matched Static Heterogeneous Clock (`static_hetero_dekker_60_4`, `s0`):**
   - Measures exact `(12, 12)` per-head mean tick rates `ḡ_{l,h}` from persisted `split_ema2_rolesplit_60_4_124m_7630steps_s0.pt`
     on the `1.31M` validation slice, loads them as non-trainable `fp32` buffers into `static_hetero_dekker_60_4`
     (identical `60+4` Dekker + V-rot + role-split `spiral_eta` init, `d_ff=3120`, `123,587,472` params), trains for
     `7,630` steps (`500.04M` tok), saves checkpoint + SHA-256, and runs the full unified eval + `B1a` prefix test.

3. **Job 3 (`B3-min`, ~$1.50, ~20 min, H100 #3) — Matched Adaptive-Without-Value-Rotation (`split_ema2_rolesplit_qk_60_4`, `s0`):**
   - Identical `split_ema2_rolesplit_60_4` architecture (`123,569,226` params, bit-identical step-0 weights) with
     Value rotation & post-SDPA output rotation turned OFF. Trains for `7,630` steps (`500.04M` tok), saves checkpoint
     + SHA-256, and runs the full unified eval + `B1a` prefix test.

Usage:
  # Local CPU smoke test ($0):
  .venv/bin/python modal_v064_closure.py --local-smoke

  # Full 3-H100 parallel closure (~25 min, ~$3.30):
  MODAL_CONFIG_PATH=.modal.toml .venv/bin/modal run modal_v064_closure.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))
if (_REPO_DIR / ".modal.toml").exists():
    os.environ.setdefault("MODAL_CONFIG_PATH", str(_REPO_DIR / ".modal.toml"))

import numpy as np
import torch
import torch.nn.functional as F

import bpe_124m
from bpe_124m import (
    CausalBPETransformer,
    ScaleLMConfig,
    _fused_qkv_dekker_60_4_qk_fwd_op,
    summarize_deep_clock_hierarchy,
)

H100_RATE_PER_SEC = 4.30 / 3600.0


def _sha256_file(path: Path) -> Dict[str, Any]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return {"file": path.name, "size_bytes": size, "sha256": h.hexdigest()}


def _err_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    af = a.detach().float()
    bf = b.detach().float()
    if not torch.isfinite(af).all():
        return {"max_abs": float("inf"), "mean_abs": float("inf"), "rel_l2": float("inf"), "finite": False}
    diff = (af - bf).abs()
    denom = float(bf.norm().item())
    return {
        "max_abs": round(float(diff.max().item()), 7),
        "mean_abs": round(float(diff.mean().item()), 7),
        "rel_l2": round(float((af - bf).norm().item() / max(denom, 1e-12)), 7),
        "finite": True,
    }


def _paired_summary(diffs: np.ndarray) -> Dict[str, Any]:
    """Compute paired mean ± SE, t-statistic, and normal/t two-sided p-value."""
    valid = diffs[np.isfinite(diffs)]
    n = int(len(valid))
    if n == 0:
        return {"n": 0, "mean": None, "se": None, "t": None, "p_two_sided": None}
    mean = float(valid.mean())
    if n == 1:
        return {"n": 1, "mean": round(mean, 5), "se": 0.0, "t": None, "p_two_sided": None}
    sd = float(valid.std(ddof=1))
    se = sd / math.sqrt(n)
    t_stat = mean / se if se > 1e-15 else 0.0
    # Accurate two-sided p-value for df = n - 1 (uses scipy if available, else regularized beta / erf fallback)
    try:
        from scipy import stats as _scipy_stats

        p_val = float(_scipy_stats.t.sf(abs(t_stat), df=n - 1) * 2.0)
    except Exception:
        # Normal approximation fallback (very accurate for df=63; exact df=2 formula for n=3)
        if n == 3:
            p_val = float(1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0))
        else:
            p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return {
        "n": n,
        "mean": round(mean, 5),
        "se": round(se, 5),
        "t": round(t_stat, 3),
        "p_two_sided": float(f"{p_val:.4e}") if p_val < 1e-4 else round(p_val, 5),
    }


# ---------------------------------------------------------------------------
# B1a: Unadapted 16k Distant-Prefix Utilization (Zero Weight Updates)
# ---------------------------------------------------------------------------


def build_prefix_utilization_masks(
    docs_arr: np.ndarray,
    target_len: int = 1024,
    local_len: int = 1024,
    top_k_common: int = 200,
    strict_2k_exclusion: bool = True,
) -> Dict[str, Any]:
    """Precompute mutually comparable distant-repeat & distant-bigram masks on the final `target_len` predictions.

    For each doc of length `T+1` (e.g., `16,385`):
      - `distant_prefix`: indices `[0, T - local_len - target_len)` (e.g., `0..14,335`)
      - `local_context`:  indices `[T - local_len - target_len, T - target_len)` (e.g., `14,336..15,359`)
      - `target_slice`:   input indices `[T - target_len, T)` predicting `y = doc[T - target_len + 1 : T + 1]`

    When `strict_2k_exclusion=True` (default), `loc_win` spans the entire retained suffix
    `doc[local_start : t + 1]` so no token or bigram accessible to the `2k` truncated or
    `Mask2k` controls can enter `distant_only_*`. Setting `strict_2k_exclusion=False`
    reproduces the historical `v0.6.4–v0.6.7` fixed `local_len`-transition lookback
    `doc[t - local_len : t + 1]`.
    """
    n_docs, cols = docs_arr.shape
    seq_len = cols - 1
    target_start = seq_len - target_len
    local_start = target_start - local_len
    assert local_start > 0, f"seq_len={seq_len} too short for local_len={local_len} + target_len={target_len}"

    # Identify top-K most frequent tokens across docs so `distant_only_rare_unigram` strips stopwords/punctuation
    vals, counts = np.unique(docs_arr, return_counts=True)
    order = np.argsort(-counts)
    common_set = set(int(v) for v in vals[order[:top_k_common]])

    m_dist_uni = np.zeros((n_docs, target_len), dtype=bool)
    m_dist_rare = np.zeros((n_docs, target_len), dtype=bool)
    m_dist_bi = np.zeros((n_docs, target_len), dtype=bool)

    for d in range(n_docs):
        doc = docs_arr[d]
        dist_slice = doc[:local_start]
        dist_tokens = set(int(t) for t in dist_slice)
        dist_bigrams = set(zip(dist_slice[:-1].tolist(), dist_slice[1:].tolist()))

        for j in range(target_len):
            t = target_start + j
            x_t = int(doc[t])
            y_t = int(doc[t + 1])
            loc_win = doc[local_start : t + 1] if strict_2k_exclusion else doc[t - local_len : t + 1]
            if y_t in dist_tokens:
                if y_t not in loc_win:
                    m_dist_uni[d, j] = True
                    if y_t not in common_set:
                        m_dist_rare[d, j] = True
            if (x_t, y_t) in dist_bigrams:
                # Check if bigram occurred in local window
                loc_bi = zip(loc_win[:-1].tolist(), loc_win[1:].tolist())
                if (x_t, y_t) not in loc_bi:
                    m_dist_bi[d, j] = True

    m_local_or_novel = ~m_dist_uni
    m_all = np.ones((n_docs, target_len), dtype=bool)
    return {
        "seq_len": seq_len,
        "local_start": local_start,
        "target_start": target_start,
        "local_len": local_len,
        "target_len": target_len,
        "masks": {
            "all_target": m_all,
            "distant_only_unigram": m_dist_uni,
            "distant_only_rare_unigram": m_dist_rare,
            "distant_only_bigram": m_dist_bi,
            "local_or_novel": m_local_or_novel,
        },
        "bucket_token_counts": {
            k: int(v.sum())
            for k, v in (
                ("all_target", m_all),
                ("distant_only_unigram", m_dist_uni),
                ("distant_only_rare_unigram", m_dist_rare),
                ("distant_only_bigram", m_dist_bi),
                ("local_or_novel", m_local_or_novel),
            )
        },
    }


@torch.no_grad()
def evaluate_unadapted_prefix_utilization(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    mask_bundle: Dict[str, Any],
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Score the identical final `target_len` suffix under intact 16k, mismatched-prefix 16k, truncated 2k, and truncated 1k."""
    model.eval()
    n_docs, cols = docs_arr.shape
    seq_len = int(mask_bundle["seq_len"])
    local_start = int(mask_bundle["local_start"])
    target_start = int(mask_bundle["target_start"])
    target_len = int(mask_bundle["target_len"])
    masks = mask_bundle["masks"]

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )

    cond_losses: Dict[str, np.ndarray] = {
        "intact_16k": np.zeros((n_docs, target_len), dtype=np.float64),
        "mismatched_prefix_16k": np.zeros((n_docs, target_len), dtype=np.float64),
        "truncated_2k": np.zeros((n_docs, target_len), dtype=np.float64),
        "truncated_1k": np.zeros((n_docs, target_len), dtype=np.float64),
    }

    def _score_suffix(seq_tokens: np.ndarray) -> np.ndarray:
        L = len(seq_tokens) - 1
        x = torch.from_numpy(seq_tokens[:L].astype(np.int64)).unsqueeze(0).to(device)
        y_tail = torch.from_numpy(seq_tokens[L - target_len + 1 : L + 1].astype(np.int64)).to(device)
        pos = torch.arange(L - target_len, L, device=device, dtype=torch.long)
        with amp_ctx:
            logits, _, _ = model(x, logits_positions=pos)
            tok_loss = F.cross_entropy(logits.float().squeeze(0), y_tail, reduction="none")
        return tok_loss.cpu().numpy().astype(np.float64)

    for d in range(n_docs):
        doc = docs_arr[d]
        donor = docs_arr[(d + 1) % n_docs]
        mismatched = np.concatenate([donor[:local_start], doc[local_start:]], axis=0)
        trunc_2k = doc[local_start:]
        trunc_1k = doc[target_start:]

        cond_losses["intact_16k"][d] = _score_suffix(doc)
        cond_losses["mismatched_prefix_16k"][d] = _score_suffix(mismatched)
        cond_losses["truncated_2k"][d] = _score_suffix(trunc_2k)
        cond_losses["truncated_1k"][d] = _score_suffix(trunc_1k)

    buckets_out: Dict[str, Any] = {}
    for bname, bmask in masks.items():
        per_doc_cond: Dict[str, np.ndarray] = {}
        cond_token_means: Dict[str, Optional[float]] = {}
        for cname, loss_mat in cond_losses.items():
            # Token-weighted overall mean across all docs
            total_cnt = int(bmask.sum())
            cond_token_means[cname] = round(float(loss_mat[bmask].mean()), 5) if total_cnt > 0 else None
            # Per-doc mean (NaN if a doc has 0 tokens in this bucket)
            doc_means = np.full(n_docs, np.nan, dtype=np.float64)
            for d in range(n_docs):
                if bmask[d].any():
                    doc_means[d] = float(loss_mat[d, bmask[d]].mean())
            per_doc_cond[cname] = doc_means

        buckets_out[bname] = {
            "total_tokens": int(bmask.sum()),
            "token_weighted_nll": cond_token_means,
            "paired_mismatch_minus_intact": _paired_summary(
                per_doc_cond["mismatched_prefix_16k"] - per_doc_cond["intact_16k"]
            ),
            "paired_trunc2k_minus_intact": _paired_summary(
                per_doc_cond["truncated_2k"] - per_doc_cond["intact_16k"]
            ),
            "paired_trunc1k_minus_intact": _paired_summary(
                per_doc_cond["truncated_1k"] - per_doc_cond["intact_16k"]
            ),
            "paired_mismatch_minus_trunc2k": _paired_summary(
                per_doc_cond["mismatched_prefix_16k"] - per_doc_cond["truncated_2k"]
            ),
        }

    return {
        "n_docs": int(n_docs),
        "seq_len": seq_len,
        "local_len": int(mask_bundle["local_len"]),
        "target_len": target_len,
        "buckets": buckets_out,
    }


# ---------------------------------------------------------------------------
# B1b: Live H100 FA3 Forward + Backward: Single-bf16 vs 2-ch Key-Only Dekker vs 4-ch Centered Dekker
# ---------------------------------------------------------------------------


class _STEBf16DekkerSplit(torch.autograd.Function):
    """Exact bf16 Dekker split with exact fp32 straight-through gradient.

    Because both `z_hi` and `z_lo` enter the dot product linearly with identical coefficient `s`,
    upstream autograd delivers `grad_hi ≈ grad_lo ≈ dL/dz`; taking `grad_hi` (matching the
    production Triton backward `dz = -dq_hi + dk_hi`) yields the exact unbiased `dL/dz` without 2x double-counting.
    """

    @staticmethod
    def forward(ctx, z_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_hi = z_f32.to(torch.bfloat16)
        z_lo = (z_f32 - z_hi.float()).to(torch.bfloat16)
        return z_hi, z_lo

    @staticmethod
    def backward(ctx, grad_hi: torch.Tensor, grad_lo: torch.Tensor) -> torch.Tensor:
        return grad_hi.float()


def _ste_bf16_dekker_split(z_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return _STEBf16DekkerSplit.apply(z_f32)


def _pack_decay_scheme(
    scheme: str,
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    clock_f32: torch.Tensor,
    lam_f32: torch.Tensor,
    D: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack identical 124 content channels + 2-ch or 4-ch decay tail into exact shape `(B, H, T, D)` in bf16."""
    B, H, T, D_c = q_c.shape
    assert D_c == D - 4
    scale_q = math.sqrt(D / D_c)
    s_bf16 = float(torch.tensor(D ** 0.25, dtype=torch.bfloat16).item())
    z_scale = math.sqrt(D) / s_bf16
    z_full = lam_f32.view(1, H, 1, 1) * clock_f32.unsqueeze(-1) * z_scale  # (B, H, T, 1) fp32

    q_scaled = (q_c.float() * scale_q).to(torch.bfloat16)
    k_bf = k_c.to(torch.bfloat16)
    s_dt = torch.full((B, H, T, 1), s_bf16, device=q_c.device, dtype=torch.bfloat16)

    if scheme == "dekker_centered_4ch":
        z_hi, z_lo = _ste_bf16_dekker_split(z_full)
        q_full = torch.cat([q_scaled, -z_hi, s_dt, -z_lo, s_dt], dim=-1)
        k_full = torch.cat([k_bf, s_dt, z_hi, s_dt, z_lo], dim=-1)
        return q_full, k_full

    zeros2 = torch.zeros((B, H, T, 2), device=q_c.device, dtype=torch.bfloat16)
    if scheme == "dekker_key_only_2ch":
        z_hi, z_lo = _ste_bf16_dekker_split(z_full)
        q_full = torch.cat([q_scaled, zeros2, s_dt, s_dt], dim=-1)
        k_full = torch.cat([k_bf, zeros2, z_hi, z_lo], dim=-1)
        return q_full, k_full

    if scheme == "single_bf16_centered_2ch":
        z_single = z_full.to(torch.bfloat16)
        q_full = torch.cat([q_scaled, zeros2, -z_single, s_dt], dim=-1)
        k_full = torch.cat([k_bf, zeros2, s_dt, z_single], dim=-1)
        return q_full, k_full

    raise ValueError(f"Unknown scheme: {scheme!r}")


def run_dekker_2ch_vs_4ch_audit(device: str = "cuda", smoke: bool = False) -> Dict[str, Any]:
    """Compare single-bf16 2-ch, Reviewer 5A key-only Dekker 2-ch, and centered Dekker 4-ch inside live SDPA/FA3."""
    torch.manual_seed(20261229)
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    B, H, D = 1, 4, 128
    D_c = D - 4
    T_ref = 256 if smoke else 2048
    scales = (10.0, 1000.0, 50000.0, 1000000.0) if smoke else (10.0, 100.0, 1000.0, 5000.0, 10000.0, 25000.0, 50000.0, 100000.0, 250000.0, 1000000.0)

    q_base = torch.randn(B, H, T_ref, D_c, device=device, dtype=torch.float32) * 0.7
    k_base = torch.randn(B, H, T_ref, D_c, device=device, dtype=torch.float32) * 0.7
    v_base = torch.randn(B, H, T_ref, D, device=device, dtype=torch.float32) * 0.5
    g_out = torch.randn(B, H, T_ref, D, device=device, dtype=torch.float32)
    raw_inc = torch.rand(B, H, T_ref, device=device, dtype=torch.float32) * 0.8 + 0.1
    raw_clk = torch.cumsum(raw_inc, dim=-1)
    raw_clk = raw_clk / raw_clk[:, :, -1:].clamp(min=1e-6)  # normalized to [0, 1]
    lam_vec = torch.full((H,), 0.035, device=device, dtype=torch.float32)
    causal_mask = torch.triu(torch.ones(T_ref, T_ref, device=device, dtype=torch.bool), diagonal=1)

    sdpa_backend_used = "cpu_math"
    if is_cuda:
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            _q_probe = torch.randn(1, 1, 64, 128, device=device, dtype=torch.bfloat16)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                _ = F.scaled_dot_product_attention(_q_probe, _q_probe, _q_probe, is_causal=True)
            sdpa_backend_used = "FLASH_ATTENTION"
        except Exception:
            sdpa_backend_used = "cuda_default_fused"

    def _run_sdpa(q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor) -> torch.Tensor:
        if sdpa_backend_used == "FLASH_ATTENTION":
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
        return F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)

    sweep_rows: List[Dict[str, Any]] = []
    for target_lam_ct in scales:
        clk_target = raw_clk * (float(target_lam_ct) / 0.035)

        # Exact fp64 ground truth
        q64 = q_base.double().detach().requires_grad_(True)
        k64 = k_base.double().detach().requires_grad_(True)
        v64 = v_base.double().detach().requires_grad_(True)
        c64 = clk_target.double().detach().requires_grad_(True)
        lam64 = lam_vec.double()

        logits64 = torch.matmul(q64, k64.transpose(-2, -1)) / math.sqrt(D_c)
        decay64 = -lam64.view(1, H, 1, 1) * (c64.unsqueeze(-1) - c64.unsqueeze(-2))
        scores64 = (logits64 + decay64).masked_fill(causal_mask.view(1, 1, T_ref, T_ref), float("-inf"))
        attn64 = torch.softmax(scores64, dim=-1)
        out64 = torch.matmul(attn64, v64)
        (out64 * g_out.double()).sum().backward()
        ref_out = out64.detach()
        ref_dq = q64.grad.detach()
        ref_dk = k64.grad.detach()
        ref_dv = v64.grad.detach()
        ref_dc = c64.grad.detach()

        row: Dict[str, Any] = {"lambda_C_T": float(target_lam_ct), "T": T_ref, "schemes": {}}
        for scheme in ("single_bf16_centered_2ch", "dekker_key_only_2ch", "dekker_centered_4ch"):
            q_in = q_base.detach().clone().requires_grad_(True)
            k_in = k_base.detach().clone().requires_grad_(True)
            v_in = v_base.to(torch.bfloat16).detach().clone().requires_grad_(True)
            c_in = clk_target.detach().clone().requires_grad_(True)
            q_p, k_p = _pack_decay_scheme(scheme, q_in, k_in, c_in, lam_vec, D=D)
            out_s = _run_sdpa(q_p, k_p, v_in)
            (out_s.float() * g_out).sum().backward()
            row["schemes"][scheme] = {
                "out": _err_stats(out_s, ref_out),
                "dq": _err_stats(q_in.grad, ref_dq),
                "dk": _err_stats(k_in.grad, ref_dk),
                "dv": _err_stats(v_in.grad, ref_dv),
                "dc": _err_stats(c_in.grad, ref_dc),
            }
        sweep_rows.append(row)

    # Part 2: Live 64k (or 1024 in smoke) H100 FA3 fwd + bwd latency, VRAM, and exact fp64 tail-512 verification
    T64k = 1024 if smoke else 65536
    tail_q = 64 if smoke else 512
    lam_roles = torch.tensor([0.0005, 0.015, 0.08, 0.30], device=device, dtype=torch.float32)
    q64k = (torch.randn(1, H, T64k, D_c, device=device, dtype=torch.float32) * 0.7)
    k64k = (torch.randn(1, H, T64k, D_c, device=device, dtype=torch.float32) * 0.7)
    v64k = (torch.randn(1, H, T64k, D, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    inc64k = torch.rand(1, H, T64k, device=device, dtype=torch.float32) * 0.8 + 0.1
    clk64k = torch.cumsum(inc64k, dim=-1)
    # Exact fp64 ground truth for final `tail_q` queries attending to ALL `T64k` keys (fits cleanly in <0.5GB VRAM!)
    q_tail64 = q64k[:, :, -tail_q:, :].double()
    k_all64 = k64k.double()
    v_all64 = v64k.double()
    c_tail64 = clk64k[:, :, -tail_q:].double()
    c_all64 = clk64k.double()
    logits_t64 = torch.matmul(q_tail64, k_all64.transpose(-2, -1)) / math.sqrt(D_c)
    decay_t64 = -lam_roles.double().view(1, H, 1, 1) * (c_tail64.unsqueeze(-1) - c_all64.unsqueeze(-2))
    q_pos = torch.arange(T64k - tail_q, T64k, device=device).view(1, 1, tail_q, 1)
    k_pos = torch.arange(0, T64k, device=device).view(1, 1, 1, T64k)
    scores_t64 = (logits_t64 + decay_t64).masked_fill(k_pos > q_pos, float("-inf"))
    ref_tail_out64 = torch.matmul(torch.softmax(scores_t64, dim=-1), v_all64)

    live_64k: Dict[str, Any] = {
        "T": T64k,
        "tail_queries_verified_exact_fp64": tail_q,
        "lam_per_head": [float(x) for x in lam_roles.cpu().tolist()],
        "lambda_C_T_per_head": [round(float(lam_roles[h] * clk64k[0, h, -1]), 2) for h in range(H)],
        "schemes": {},
    }
    for scheme in ("single_bf16_centered_2ch", "dekker_key_only_2ch", "dekker_centered_4ch"):
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        q_in = q64k.detach().clone().requires_grad_(True)
        k_in = k64k.detach().clone().requires_grad_(True)
        v_in = v64k.detach().clone().requires_grad_(True)
        c_in = clk64k.detach().clone().requires_grad_(True)

        # Warmup once on CUDA
        if is_cuda:
            qp_w, kp_w = _pack_decay_scheme(scheme, q_in.detach(), k_in.detach(), c_in.detach(), lam_roles, D=D)
            _ = _run_sdpa(qp_w, kp_w, v_in.detach())
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t_f0 = time.perf_counter()
        q_p, k_p = _pack_decay_scheme(scheme, q_in, k_in, c_in, lam_roles, D=D)
        out_64k = _run_sdpa(q_p, k_p, v_in)
        if is_cuda:
            torch.cuda.synchronize()
        fwd_ms = round((time.perf_counter() - t_f0) * 1000.0, 2)

        t_b0 = time.perf_counter()
        out_64k.float().square().mean().backward()
        if is_cuda:
            torch.cuda.synchronize()
        bwd_ms = round((time.perf_counter() - t_b0) * 1000.0, 2)
        vram_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3) if is_cuda else 0.0

        per_head_tail = {
            f"h{h}_lamCT_{round(float(lam_roles[h] * clk64k[0, h, -1]), 1)}": _err_stats(
                out_64k[:, h : h + 1, -tail_q:, :], ref_tail_out64[:, h : h + 1, :, :]
            )
            for h in range(H)
        }
        live_64k["schemes"][scheme] = {
            "fwd_ms": fwd_ms,
            "bwd_ms": bwd_ms,
            "peak_vram_gb": vram_gb,
            "out_all_finite": bool(torch.isfinite(out_64k).all().item()),
            "grads_all_finite": bool(
                torch.isfinite(q_in.grad).all().item()
                and torch.isfinite(k_in.grad).all().item()
                and torch.isfinite(v_in.grad).all().item()
                and torch.isfinite(c_in.grad).all().item()
            ),
            "tail_exact_fp64_all_heads": _err_stats(out_64k[:, :, -tail_q:, :], ref_tail_out64),
            "tail_exact_fp64_per_head": per_head_tail,
        }

    return {
        "device": torch.cuda.get_device_name(0) if is_cuda else "cpu",
        "torch_version": torch.__version__,
        "sdpa_backend": sdpa_backend_used,
        "sweep_exact_fp64": sweep_rows,
        "live_64k_fa3": live_64k,
    }


def run_qk_dekker_triton_parity(device: str = "cuda") -> Dict[str, Any]:
    """Verify live Triton vs PyTorch fwd/bwd parity for `_fused_qkv_dekker_60_4_qk_fwd_op`."""
    torch.manual_seed(20261229)
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    has_triton = bool(bpe_124m.HAS_TRITON and is_cuda)
    B, H, T_k, D64 = 2, 12, 257, 64
    inv_f64 = 1.0 / (10000.0 ** (torch.arange(0, D64, 2, device=device, dtype=torch.float32) / D64))
    checks: Dict[str, Any] = {}
    for dt in (torch.float32, torch.bfloat16) if is_cuda else (torch.float32,):
        dname = "fp32" if dt == torch.float32 else "bf16"
        tol_rel = 1e-4 if dt == torch.float32 else 1.5e-2
        qkv0 = (torch.randn(B, T_k, H, 184, device=device, dtype=torch.float32) * 0.5).to(dt)
        clk0 = torch.cumsum(torch.rand(B, H, T_k, device=device, dtype=torch.float32) * 0.5, dim=-1)
        lam0 = torch.linspace(0.005, 0.08, H, device=device, dtype=torch.float32)
        gq = torch.randn(B, H, T_k, D64, device=device, dtype=dt)
        gk = torch.randn(B, H, T_k, D64, device=device, dtype=dt)
        gv = torch.randn(B, H, T_k, D64, device=device, dtype=dt)

        def _run(use_t: bool):
            old = bpe_124m.HAS_TRITON
            bpe_124m.HAS_TRITON = use_t and has_triton
            try:
                qkv = qkv0.clone().requires_grad_(True)
                clk = clk0.clone().requires_grad_(True)
                lam = lam0.clone().requires_grad_(True)
                q, k, v = _fused_qkv_dekker_60_4_qk_fwd_op(qkv, clk, lam, inv_f64)
                ((q.float() * gq.float()).sum() + (k.float() * gk.float()).sum() + (v.float() * gv.float()).sum()).backward()
                return (q, k, v), (qkv.grad, clk.grad, lam.grad)
            finally:
                bpe_124m.HAS_TRITON = old

        (qt, kt, vt), (dqkvt, dct, dlt) = _run(True)
        (qr, kr, vr), (dqkvr, dcr, dlr) = _run(False)
        res = {
            "q": _err_stats(qt, qr),
            "k": _err_stats(kt, kr),
            "v": _err_stats(vt, vr),
            "dqkv": _err_stats(dqkvt, dqkvr),
            "dclock": _err_stats(dct, dcr),
            "dlam": _err_stats(dlt, dlr),
        }
        res["passed"] = all(v["rel_l2"] < tol_rel or v["max_abs"] < 2e-3 for v in res.values())
        checks[f"bpe_fused_qkv_dekker_60_4_qk_{dname}"] = res
    return {"triton_active": has_triton, "checks": checks, "all_passed": all(v["passed"] for v in checks.values())}


@torch.no_grad()
def measure_per_head_mean_rates(
    model: CausalBPETransformer,
    val_tokens: np.ndarray,
    seq_len: int = 1024,
    batch_size: int = 32,
    n_batches: int = 40,
    device: str = "cuda",
    use_bf16: bool = True,
) -> List[List[float]]:
    """Measure exact per-(layer, head) mean clock increment `ḡ_{l,h}` on disjoint validation batches."""
    model.eval()
    L = len(model.blocks)
    H = model.cfg.n_heads
    sums = torch.zeros((L, H), device="cpu", dtype=torch.float64)
    count = 0
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )
    stride = batch_size * seq_len
    max_b = min(n_batches, max(1, (len(val_tokens) - 1) // stride))
    for bi in range(max_b):
        off = bi * stride
        x_np = val_tokens[off : off + stride].reshape(batch_size, seq_len).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        with amp_ctx:
            _, _, diags = model(x, return_diagnostics=True)
        assert diags is not None and len(diags) == L
        for li in range(L):
            sums[li] += diags[li]["g"].float().mean(dim=(0, 2)).cpu().double()
        count += 1
    means = (sums / max(1, count)).tolist()
    return [[round(float(v), 6) for v in row] for row in means]


# ---------------------------------------------------------------------------
# Modal App & 3 Parallel H100 Jobs
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False


if HAS_MODAL:
    app = modal.App("state-gated-rope-v064-closure")
    fw_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=False)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.5.0", "triton>=3.0.0", "numpy", "scipy", "tiktoken>=0.7", "datasets", "huggingface_hub")
        .add_local_python_source("state_gated_rope")
        .add_local_file(str(_REPO_DIR / "bpe_124m.py"), "/root/bpe_124m.py")
        .add_local_file(str(_REPO_DIR / "modal_fineweb_124m.py"), "/root/modal_fineweb_124m.py")
        .add_local_file(str(_REPO_DIR / "modal_decisive_closure.py"), "/root/modal_decisive_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_reviewer2_v04_closure.py"), "/root/modal_reviewer2_v04_closure.py")
    )

    def _load_124m_ckpt(path: Path, arm: str, device: str = "cuda") -> CausalBPETransformer:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ScaleLMConfig(**ck["cfg"]) if "cfg" in ck and isinstance(ck["cfg"], dict) else ScaleLMConfig()
        m = CausalBPETransformer(cfg, arm=arm)
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.to(device).eval()

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=1800, scaledown_window=2)
    def run_b1_eval_and_dekker_audit_h100() -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        t0 = time.time()
        fw_vol.reload()

        # 1. B1c: New QK-only Dekker Triton parity
        print("[Job 1 1/3] Checking H100 Triton parity for QK-only Dekker op...", flush=True)
        qk_parity = run_qk_dekker_triton_parity("cuda")
        print(f"[Job 1 1/3] QK-only Triton parity all_passed={qk_parity['all_passed']}", flush=True)

        # 2. B1b: Live H100 FA3 2-ch vs 4-ch Dekker audit
        print("[Job 1 2/3] Running live H100 FA3 2-ch key-only vs 4-ch centered Dekker sweep + 64k benchmark...", flush=True)
        dekker_audit = run_dekker_2ch_vs_4ch_audit("cuda", smoke=False)
        print("[Job 1 2/3] Dekker audit complete!", flush=True)

        # 3. B1a: Unadapted 16k distant-prefix utilization across saved checkpoints
        print("[Job 1 3/3] Evaluating unadapted 16k distant-prefix utilization (n=64 docs)...", flush=True)
        base = Path("/fw_cache/fineweb_edu_gpt2")
        ckpt_dir = Path("/fw_cache/checkpoints")
        docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
        mask_bundle = build_prefix_utilization_masks(docs_16k, target_len=1024, local_len=1024, top_k_common=200)
        print(f"[Job 1 3/3] Bucket token counts: {mask_bundle['bucket_token_counts']}", flush=True)

        eval_specs: List[Tuple[str, str, str, Optional[str]]] = [
            ("standard_rope_s0", "standard_rope", "standard_rope_124m_7630steps_s0.pt", None),
            ("standard_rope_static_yarn_s0", "standard_rope", "standard_rope_124m_7630steps_s0.pt", "yarn"),
            ("standard_rope_dyn_yarn_s0", "standard_rope", "standard_rope_124m_7630steps_s0.pt", "true_dynamic_yarn"),
            ("standard_rope_wallclock_8800_s0", "standard_rope", "standard_rope_124m_wallclock_8800steps_s0.pt", None),
            ("standard_rope_wallclock_8800_static_yarn_s0", "standard_rope", "standard_rope_124m_wallclock_8800steps_s0.pt", "yarn"),
            ("irope_3to1_s0", "irope_3to1", "irope_3to1_124m_7630steps_s0.pt", None),
            ("irope_3to1_nope_mscale_s0", "irope_3to1", "irope_3to1_124m_7630steps_s0.pt", "nope_mscale"),
            ("fox_dekker_scalar_s0", "fox_dekker_scalar", "fox_dekker_scalar_124m_7630steps_s0.pt", None),
            ("fixed_spiral_62_2_s0", "fixed_spiral_62_2", "fixed_spiral_62_2_124m_7630steps_s0.pt", None),
            ("unary_spiral_dekker_60_4_s0", "unary_spiral_dekker_60_4", "unary_spiral_dekker_60_4_124m_7630steps_s0.pt", None),
            ("v2_spiral_62_2_s0", "v2_spiral_62_2", "v2_spiral_62_2_124m_7630steps_s0.pt", None),
            ("split_ema2_rolesplit_60_4_s0", "split_ema2_rolesplit_60_4", "split_ema2_rolesplit_60_4_124m_7630steps_s0.pt", None),
            ("split_ema2_rolesplit_60_4_vault_mscale_s0", "split_ema2_rolesplit_60_4", "split_ema2_rolesplit_60_4_124m_7630steps_s0.pt", "vault_mscale"),
            ("split_ema2_rolesplit_60_4_s1", "split_ema2_rolesplit_60_4", "split_ema2_rolesplit_60_4_124m_7630steps_s1.pt", None),
            ("split_ema2_rolesplit_60_4_s2", "split_ema2_rolesplit_60_4", "split_ema2_rolesplit_60_4_124m_7630steps_s2.pt", None),
        ]

        prefix_results: Dict[str, Any] = {}
        for label, arm, fname, mode in eval_specs:
            p = ckpt_dir / fname
            if not p.exists():
                prefix_results[label] = {"error": f"missing {fname}"}
                continue
            m = _load_124m_ckpt(p, arm, "cuda")
            if mode in ("yarn", "true_dynamic_yarn"):
                m.set_rope_scaling(mode, orig_max_len=1024)
            elif mode == "nope_mscale":
                m.set_nope_mscale(True, orig_max_len=1024, beta=0.1)
            elif mode == "vault_mscale":
                m.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
            res = evaluate_unadapted_prefix_utilization(m, docs_16k, mask_bundle, device="cuda", use_bf16=True)
            prefix_results[label] = res
            b_all = res["buckets"]["all_target"]
            b_bi = res["buckets"]["distant_only_bigram"]
            b_rare = res["buckets"]["distant_only_rare_unigram"]
            print(
                f"  -> {label:44s} all_Δ(mis-int)={b_all['paired_mismatch_minus_intact']['mean']:+.4f} "
                f"rare_Δ={b_rare['paired_mismatch_minus_intact']['mean']:+.4f} "
                f"bi_Δ={b_bi['paired_mismatch_minus_intact']['mean']:+.4f} (p={b_bi['paired_mismatch_minus_intact']['p_two_sided']})",
                flush=True,
            )
            del m
            torch.cuda.empty_cache()

        wall = round(time.time() - t0, 2)
        return {
            "wall_sec": wall,
            "estimated_usd": round(wall * H100_RATE_PER_SEC, 3),
            "qk_dekker_triton_parity": qk_parity,
            "dekker_2ch_vs_4ch_h100": dekker_audit,
            "prefix_utilization_16k": {
                "bucket_token_counts": mask_bundle["bucket_token_counts"],
                "models": prefix_results,
            },
        }

    def _train_and_audit_124m_arm_h100(
        arm: str,
        seed: int = 0,
        steps: int = 7630,
        static_rates_from_rolesplit_s0: bool = False,
    ) -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        t0 = time.time()
        fw_vol.reload()

        import tiktoken
        from datasets import load_dataset
        from modal_decisive_closure import (
            _eval_full_disjoint_shard,
            _eval_lambada_openai,
            _eval_structured_code_stratified_fixed,
            build_bpe_indentation_tables,
            run_frozen_clock_probe_and_long_kv_eval,
        )
        from modal_fineweb_124m import (
            benchmark_throughput_tok_per_sec,
            evaluate_lm_loss,
            evaluate_per_position_lm_loss,
        )
        from modal_reviewer2_v04_closure import evaluate_single_doc_16k_array

        base = Path("/fw_cache/fineweb_edu_gpt2")
        ckpt_dir = Path("/fw_cache/checkpoints")
        train_mm = np.memmap(base / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(base / "val_5M.bin", dtype=np.uint16, mode="r")
        docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
        py_val = np.memmap(base / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        cues = json.loads((base / "cues_meta.json").read_text())

        measured_rates: Optional[List[List[float]]] = None
        if static_rates_from_rolesplit_s0:
            src_ckpt = ckpt_dir / "split_ema2_rolesplit_60_4_124m_7630steps_s0.pt"
            print(f"[{arm}] Measuring per-head mean tick rates from {src_ckpt.name}...", flush=True)
            m_src = _load_124m_ckpt(src_ckpt, "split_ema2_rolesplit_60_4", "cuda")
            measured_rates = measure_per_head_mean_rates(m_src, val_mm, seq_len=1024, batch_size=32, n_batches=40, device="cuda", use_bf16=True)
            del m_src
            torch.cuda.empty_cache()
            flat_r = [v for row in measured_rates for v in row]
            print(
                f"[{arm}] Extracted 12x12 mean rates: min={min(flat_r):.4f}, median={float(np.median(flat_r)):.4f}, max={max(flat_r):.4f}",
                flush=True,
            )

        seq_len = 1024
        micro_bs = 32
        grad_accum = 2
        global_batch_toks = micro_bs * grad_accum * seq_len  # 65,536

        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_float32_matmul_precision("high")
        rng = np.random.default_rng(1000 + 31 * seed)

        cfg = ScaleLMConfig()
        raw_model = CausalBPETransformer(cfg, arm=arm).to("cuda")
        if measured_rates is not None:
            raw_model.set_static_clock_rates(measured_rates)
        n_params = raw_model.count_parameters()
        model_for_train = torch.compile(raw_model)

        decay_params = [p for p in raw_model.parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for p in raw_model.parameters() if p.requires_grad and p.dim() < 2]
        opt = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": 0.1},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=6e-4,
            betas=(0.9, 0.95),
            fused=True,
        )

        lr_max, lr_min = 6e-4, 6e-5
        warmup = 200
        max_start = max(1, len(train_mm) - seq_len - 2)
        amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

        loss_log: List[Dict[str, Any]] = []
        t_train0 = time.time()
        print(
            f"[{arm}] Training s{seed}: params={n_params:,} d_ff={raw_model.d_ff} steps={steps} ({steps*global_batch_toks/1e6:.2f}M tok)...",
            flush=True,
        )
        for step in range(1, steps + 1):
            if step <= warmup:
                lr = lr_max * (step / warmup)
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                starts = rng.integers(0, max_start, size=micro_bs)
                x_np = np.stack([train_mm[s : s + seq_len] for s in starts]).astype(np.int64)
                y_np = np.stack([train_mm[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
                x = torch.from_numpy(x_np).to("cuda")
                y = torch.from_numpy(y_np).to("cuda")
                with amp_ctx:
                    _, loss, _ = model_for_train(x, targets=y)
                assert loss is not None
                (loss / grad_accum).backward()
                step_loss += float(loss.item()) / grad_accum

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()

            if step % 763 == 0 or step == steps:
                elapsed = round(time.time() - t_train0, 2)
                loss_log.append({"step": step, "tokens": step * global_batch_toks, "train_loss": round(step_loss, 4), "sec": elapsed})
                print(f"[{arm}] step {step}/{steps} loss={step_loss:.4f} ({elapsed:.1f}s)", flush=True)

        pretrain_sec = round(time.time() - t_train0, 2)
        if measured_rates is not None:
            # Verify static rates buffer did not drift
            for li, exp_r in enumerate(measured_rates):
                got_r = raw_model.blocks[li].attn.static_rates.cpu().tolist()
                assert max(abs(a - b) for a, b in zip(got_r, exp_r)) < 1e-6

        # Save pure unprobed checkpoint + commit immediately
        ckpt_path = ckpt_dir / f"{arm}_124m_{steps}steps_s{seed}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arm": arm,
                "seed": seed,
                "params": n_params,
                "d_ff": raw_model.d_ff,
                "completed_steps": steps,
                "tokens_trained": steps * global_batch_toks,
                "pretrain_sec": pretrain_sec,
                "cfg": dict(cfg.__dict__),
                "static_rates": measured_rates,
                "state_dict": {
                    k: v.detach().to(torch.bfloat16).cpu() if (v.is_floating_point() and "static_rates" not in k) else v.detach().cpu()
                    for k, v in raw_model.state_dict().items()
                },
            },
            ckpt_path,
        )
        fw_vol.commit()
        ckpt_hash = _sha256_file(ckpt_path)

        # Pure unprobed evaluations
        raw_model.eval()
        lm_1p31m = evaluate_lm_loss(raw_model, val_mm, seq_len=seq_len, batch_size=micro_bs, n_batches=40, device="cuda", use_bf16=True)
        fw_5m = _eval_full_disjoint_shard(raw_model, val_mm, seq_len, "cuda")
        enc = tiktoken.get_encoding("gpt2")
        tables = build_bpe_indentation_tables(enc, enc.eot_token)
        py_res = _eval_structured_code_stratified_fixed(raw_model, py_val, tables, seq_len, "cuda")
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)
        wt_res = _eval_full_disjoint_shard(raw_model, wt_tokens, seq_len, "cuda")
        lam_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        lam_res = _eval_lambada_openai(raw_model, enc, lam_rows, "cuda")

        # Throughput benchmark
        tps_train_compiled = benchmark_throughput_tok_per_sec(model_for_train, seq_len=1024, batch_size=32, device="cuda", use_bf16=True)
        tps_train_eager = benchmark_throughput_tok_per_sec(raw_model, seq_len=1024, batch_size=16, device="cuda", use_bf16=True)
        tps_4k_compiled = benchmark_throughput_tok_per_sec(model_for_train, seq_len=4096, batch_size=8, device="cuda", use_bf16=True)

        # Clock hierarchy diagnostics
        sample_x = torch.from_numpy(val_mm[: 8 * 1024].reshape(8, 1024).astype(np.int64)).to("cuda")
        b_set = set(int(t) for t in cues["boundary_tokens"])
        prev_is_punct = np.isin(val_mm[: 8 * 1024].reshape(8, 1024)[:, :-1], list(b_set))
        b_mask = np.concatenate([np.ones((8, 1), dtype=np.float32), prev_is_punct.astype(np.float32)], axis=1)
        clock_diag = summarize_deep_clock_hierarchy(raw_model, sample_x, torch.from_numpy(b_mask).to("cuda"))

        # Single-doc 16k n=64 (raw & vault_mscale) + stream 16k
        doc16k_raw = evaluate_single_doc_16k_array(raw_model, docs_16k, "cuda", use_bf16=True)
        raw_model.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
        doc16k_vm = evaluate_single_doc_16k_array(raw_model, docs_16k, "cuda", use_bf16=True)
        raw_model.set_vault_mscale(False)
        stream_16k = evaluate_per_position_lm_loss(raw_model, val_mm, seq_len=16384, batch_size=2, n_seqs=64, device="cuda", use_bf16=True)

        # Unadapted 16k distant-prefix utilization (exact same B1a protocol!)
        mask_bundle = build_prefix_utilization_masks(docs_16k, target_len=1024, local_len=1024, top_k_common=200)
        prefix_raw = evaluate_unadapted_prefix_utilization(raw_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
        raw_model.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
        prefix_vm = evaluate_unadapted_prefix_utilization(raw_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
        raw_model.set_vault_mscale(False)

        # 400-step frozen-clock task-adapted 1k..16k retrieval
        _, frozen_kv = run_frozen_clock_probe_and_long_kv_eval(
            unprobed_model=raw_model,
            train_tokens=train_mm,
            val_tokens=val_mm,
            cue_bundle=cues,
            probe_steps=400,
            seq_len=1024,
            micro_batch_size=32,
            eval_seq_lengths=(1024, 4096, 8192, 16384),
            n_eval_kv=128,
            device="cuda",
        )

        wall = round(time.time() - t0, 2)
        result_payload = {
            "arm": arm,
            "seed": seed,
            "params": n_params,
            "d_ff": raw_model.d_ff,
            "completed_steps": steps,
            "tokens_trained": steps * global_batch_toks,
            "pretrain_sec": pretrain_sec,
            "total_wall_sec": wall,
            "estimated_usd": round(wall * H100_RATE_PER_SEC, 3),
            "checkpoint": ckpt_hash,
            "loss_log": loss_log,
            "static_rates_12x12": measured_rates,
            "throughput": {
                "train_1024_compiled_tok_s": tps_train_compiled,
                "train_1024_eager_tok_s": tps_train_eager,
                "long_4096_compiled_tok_s": tps_4k_compiled,
            },
            "lm_1p31m": lm_1p31m,
            "fineweb_5m": fw_5m,
            "wikitext103": wt_res,
            "lambada": lam_res,
            "python_2m": py_res,
            "clock_diag": clock_diag,
            "doc16k_n64_raw": doc16k_raw,
            "doc16k_n64_vault_mscale": doc16k_vm,
            "stream_16k": stream_16k,
            "prefix_utilization_16k_raw": prefix_raw,
            "prefix_utilization_16k_vault_mscale": prefix_vm,
            "frozen_clock_kv_1k_4k_8k_16k": frozen_kv,
        }
        vol_res_dir = Path("/fw_cache/v064_results")
        vol_res_dir.mkdir(parents=True, exist_ok=True)
        (vol_res_dir / f"{arm}_s{seed}.json").write_text(json.dumps(result_payload, indent=2))
        fw_vol.commit()
        print(
            f"[{arm}] DONE in {wall:.1f}s (${wall*H100_RATE_PER_SEC:.2f}) -> persisted to volume: "
            f"1.31M={lm_1p31m['val_loss_nats']:.4f} 5M={fw_5m['nll_nats']:.4f} "
            f"WT={wt_res['ppl']:.2f} LAMB={lam_res['lambada_acc']*100:.2f}%/{lam_res['lambada_ppl']:.1f} "
            f"Py={py_res['code_all_ppl']:.2f} ind12={py_res['code_first_tok_indent12_nll']:.3f} "
            f"16kQ4={doc16k_raw['quarter_means_nats'][3]:.4f}/{doc16k_vm['quarter_means_nats'][3]:.4f} "
            f"KV16k(P)={frozen_kv['T16384_prose_overwritten_acc']*100:.1f}%/{frozen_kv['T16384_prose_untouched_acc']*100:.1f}% "
            f"KV16k(B)={frozen_kv['T16384_boilerplate_overwritten_acc']*100:.1f}%/{frozen_kv['T16384_boilerplate_untouched_acc']*100:.1f}% "
            f"tps1k={tps_train_compiled:.0f}",
            flush=True,
        )
        return result_payload

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=3600, scaledown_window=2)
    def run_b2_static_hetero_124m_h100(seed: int = 0, steps: int = 7630) -> Dict[str, Any]:
        return _train_and_audit_124m_arm_h100(
            arm="static_hetero_dekker_60_4",
            seed=seed,
            steps=steps,
            static_rates_from_rolesplit_s0=True,
        )

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=3600, scaledown_window=2)
    def run_b3min_rolesplit_qk_124m_h100(seed: int = 0, steps: int = 7630) -> Dict[str, Any]:
        return _train_and_audit_124m_arm_h100(
            arm="split_ema2_rolesplit_qk_60_4",
            seed=seed,
            steps=steps,
            static_rates_from_rolesplit_s0=False,
        )

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=600, scaledown_window=2)
    def run_b1b_dekker_only_h100() -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        t0 = time.time()
        fw_vol.reload()
        qk_parity = run_qk_dekker_triton_parity("cuda")
        dekker_audit = run_dekker_2ch_vs_4ch_audit("cuda", smoke=False)
        wall = round(time.time() - t0, 2)
        payload = {
            "qk_dekker_triton_parity": qk_parity,
            "dekker_2ch_vs_4ch_h100": dekker_audit,
            "wall_sec": wall,
            "estimated_usd": round(wall * H100_RATE_PER_SEC, 3),
        }
        vol_res_dir = Path("/fw_cache/v064_results")
        vol_res_dir.mkdir(parents=True, exist_ok=True)
        (vol_res_dir / "v064_dekker_2ch_vs_4ch_h100.json").write_text(json.dumps(payload, indent=2))
        fw_vol.commit()
        print(f"[DONE B1b fixed dc] ${payload['estimated_usd']:.3f} ({wall:.1f}s) -> persisted to volume", flush=True)
        return payload

    @app.local_entrypoint()
    def main(only: str = "all") -> None:
        res_dir = _REPO_DIR / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        h1 = h1b = h2 = h3 = None
        if only in ("all", "b1"):
            h1 = run_b1_eval_and_dekker_audit_h100.spawn()
        if only in ("b1b", "b2_b3min_and_b1b"):
            h1b = run_b1b_dekker_only_h100.spawn()
        if only in ("all", "b2", "b2_b3min_and_b1b"):
            h2 = run_b2_static_hetero_124m_h100.spawn(seed=0, steps=7630)
        if only in ("all", "b3min", "b2_b3min_and_b1b"):
            h3 = run_b3min_rolesplit_qk_124m_h100.spawn(seed=0, steps=7630)

        total_usd = 0.0
        out_closure: Dict[str, Any] = {}

        if h1b is not None:
            r1b = h1b.get()
            total_usd += float(r1b["estimated_usd"])
            (res_dir / "v064_dekker_2ch_vs_4ch_h100.json").write_text(json.dumps(r1b, indent=2))
            print(f"[DONE Job 1b (B1b)] ${r1b['estimated_usd']:.3f} ({r1b['wall_sec']:.1f}s)", flush=True)

        if h1 is not None:
            r1 = h1.get()
            total_usd += float(r1["estimated_usd"])
            (res_dir / "v064_dekker_2ch_vs_4ch_h100.json").write_text(
                json.dumps(
                    {
                        "qk_dekker_triton_parity": r1["qk_dekker_triton_parity"],
                        "dekker_2ch_vs_4ch_h100": r1["dekker_2ch_vs_4ch_h100"],
                        "wall_sec": r1["wall_sec"],
                        "estimated_usd": r1["estimated_usd"],
                    },
                    indent=2,
                )
            )
            (res_dir / "v064_prefix_utilization_16k.json").write_text(
                json.dumps(r1["prefix_utilization_16k"], indent=2)
            )
            print(f"[DONE Job 1 (B1)] ${r1['estimated_usd']:.3f} ({r1['wall_sec']:.1f}s)", flush=True)

        if h2 is not None:
            r2 = h2.get()
            total_usd += float(r2["estimated_usd"])
            out_closure["b2_static_hetero_dekker_60_4"] = r2
            (res_dir / "v064_b2_static_hetero_124m.json").write_text(json.dumps(r2, indent=2))
            print(f"[DONE Job 2 (B2)] ${r2['estimated_usd']:.3f} ({r2['total_wall_sec']:.1f}s)", flush=True)

        if h3 is not None:
            r3 = h3.get()
            total_usd += float(r3["estimated_usd"])
            out_closure["b3min_split_ema2_rolesplit_qk_60_4"] = r3
            (res_dir / "v064_b3min_rolesplit_qk_124m.json").write_text(json.dumps(r3, indent=2))
            print(f"[DONE Job 3 (B3-min)] ${r3['estimated_usd']:.3f} ({r3['total_wall_sec']:.1f}s)", flush=True)

        if out_closure:
            # Merge B2 & B3-min prefix utilization into v064_prefix_utilization_16k.json if present
            pf_path = res_dir / "v064_prefix_utilization_16k.json"
            if pf_path.exists():
                pf = json.loads(pf_path.read_text())
                if "b2_static_hetero_dekker_60_4" in out_closure:
                    pf["models"]["static_hetero_dekker_60_4_s0"] = out_closure["b2_static_hetero_dekker_60_4"]["prefix_utilization_16k_raw"]
                    pf["models"]["static_hetero_dekker_60_4_vault_mscale_s0"] = out_closure["b2_static_hetero_dekker_60_4"]["prefix_utilization_16k_vault_mscale"]
                if "b3min_split_ema2_rolesplit_qk_60_4" in out_closure:
                    pf["models"]["split_ema2_rolesplit_qk_60_4_s0"] = out_closure["b3min_split_ema2_rolesplit_qk_60_4"]["prefix_utilization_16k_raw"]
                    pf["models"]["split_ema2_rolesplit_qk_60_4_vault_mscale_s0"] = out_closure["b3min_split_ema2_rolesplit_qk_60_4"]["prefix_utilization_16k_vault_mscale"]
                pf_path.write_text(json.dumps(pf, indent=2))

        print(f"=== ALL v0.6.4 CLOSURE JOBS COMPLETE | Total est USD: ${total_usd:.2f} ===", flush=True)


def _run_local_smoke() -> None:
    print("=== Local CPU Smoke Test for modal_v064_closure.py ($0) ===", flush=True)
    # 1. QK-only Dekker parity on CPU
    p_qk = run_qk_dekker_triton_parity("cpu")
    assert p_qk["all_passed"], p_qk
    print("  [OK] QK-only Dekker CPU parity passed.")

    # 2. Dekker 2-ch vs 4-ch sweep & 1k smoke on CPU
    d_res = run_dekker_2ch_vs_4ch_audit("cpu", smoke=True)
    for row in d_res["sweep_exact_fp64"]:
        s4 = row["schemes"]["dekker_centered_4ch"]
        s2 = row["schemes"]["dekker_key_only_2ch"]
        s1 = row["schemes"]["single_bf16_centered_2ch"]
        print(
            f"  [OK] lam*CT={row['lambda_C_T']:9.1f}: out/dc rel_l2 "
            f"single2={s1['out']['rel_l2']:.4f}/{s1['dc']['rel_l2']:.4f}, "
            f"keyOnly2={s2['out']['rel_l2']:.4f}/{s2['dc']['rel_l2']:.4f}, "
            f"centered4={s4['out']['rel_l2']:.4f}/{s4['dc']['rel_l2']:.4f}"
        )

    # 3. Prefix utilization mask & eval smoke on synthetic mini docs
    rng = np.random.default_rng(7)
    mini_docs = rng.integers(5, 120, size=(4, 257), dtype=np.uint16)
    mb = build_prefix_utilization_masks(mini_docs, target_len=64, local_len=64, top_k_common=10)
    cfg = ScaleLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=3, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    m_src = CausalBPETransformer(cfg, arm="split_ema2_rolesplit_60_4").eval()
    rates = measure_per_head_mean_rates(m_src, mini_docs.reshape(-1), seq_len=64, batch_size=2, n_batches=2, device="cpu", use_bf16=False)
    m_b2 = CausalBPETransformer(cfg, arm="static_hetero_dekker_60_4").eval()
    m_b2.set_static_clock_rates(rates)
    pu_b2 = evaluate_unadapted_prefix_utilization(m_b2, mini_docs, mb, device="cpu", use_bf16=False)
    assert pu_b2["buckets"]["all_target"]["total_tokens"] == 4 * 64
    m_b3 = CausalBPETransformer(cfg, arm="split_ema2_rolesplit_qk_60_4").eval()
    pu_b3 = evaluate_unadapted_prefix_utilization(m_b3, mini_docs, mb, device="cpu", use_bf16=False)
    assert pu_b3["buckets"]["all_target"]["total_tokens"] == 4 * 64
    print("  [OK] Prefix utilization + B2 rate transfer + B3-min smoke passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()
    if args.local_smoke:
        _run_local_smoke()
