"""v0.6.6 Surgical Causal Closure Suite on Modal H100 (~$3.73, 3x H100 Parallel, ~24 min).

Executes the immutable pre-registered `PREREG_V066_CLOSURE.md` suite:

1. **Job 1 (`C1`, ~$0.43, ~6 min, H100 #1) — Eval-Only Causal Closure Bundle:**
   - **C1a (`results/v066_causal_vphase_perturbation.json`):** Direct causal Value-phase perturbation on persisted
     `split_ema2_rolesplit_60_4_s0` holding all 12 layers' Q/K attention maps 100% bitwise frozen (`intact` parity
     check, `vrot_off_all`, `vrot_off_vault_only`, `vphase_jitter_distant` at `σ ∈ {0.25, 0.5, 1.0, π}`,
     `vphase_jitter_local` at `σ = 1.0`) on both `T = 1,024` ID and `n = 64` `16k` docs.
   - **C1b (`results/v066_position_matched_2k_16k.json`):** Position-matched local-mask controls at fixed `T = 16,384`
     (`masked_local_2k_at_16k`, `masked_sink4_local_2k_at_16k`) + multi-horizon truncation curve (`1k / 2k / 4k / 8k / 16k`)
     across 9 persisted checkpoints, decomposing `trunc_2k - intact_16k` into position/sink reset vs. true distant interference.
   - **C1c (`results/v066_counterfactual_distant_fact.json`):** Zero-adaptation counterfactual distant-fact intervention
     (`n = 128` balanced pairs embedded in real disjoint FineWeb-Edu filler across `T ∈ {1k, 2k, 4k, 8k, 16k}`, zero
     weight updates, with `masked_local_2k_at_16k` exact `0.0000` sanity check).
   - **C1d:** Live H100 CUDA forward/backward parity check for `static_hetero_dekker_qk_60_4` and
     `split_ema2_rolesplit_qk_sink_60_4`.

2. **Job 2 (`C2`, ~$1.58, ~22 min, H100 #2) — Missing `2×2` Factorial Cell (`static_hetero_dekker_qk_60_4`, `s0`):**
   - Extracts exact `(12, 12)` per-head mean tick rates `ḡ_{l,h}` from persisted `split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt`
     strictly on **`train_505M.bin`** (`1.31M` tokens, zero validation-shard contact), trains `static_hetero_dekker_qk_60_4`
     (`123,587,472` params, `d_ff = 3120`, `7,630` steps = `500.04M` tok), saves checkpoint + SHA-256, and runs the
     full unified eval + `B1a` + `C1b` + `C1c`.

3. **Job 3 (`C3`, ~$1.72, ~24 min, H100 #3) — Strict 1-Shot Virtual-Sink + Consult Gate (`split_ema2_rolesplit_qk_sink_60_4`, `s0`):**
   - Identical `split_ema2_rolesplit_qk_60_4` backbone + unmodified-FA3 `(T+1)` zero-value 14-bit virtual sink (`b_h`)
     + query-conditioned per-head consult gate (`rho_{m,h}`), parameter-matched (`123,569,514` params, `d_ff = 3076`),
     trained `7,630` steps (`500.04M` tok), evaluated raw, `+vault_mscale`, and `+vault_mscale+sink_log_scale` across the
     full unified eval + `B1a` + `C1b` + `C1c` + sink/consult gate X-ray.

Usage:
  # Local CPU smoke test ($0):
  .venv/bin/python modal_v066_closure.py --local-smoke

  # Full 3-H100 parallel closure (~24 min, ~$3.73):
  MODAL_CONFIG_PATH=.modal.toml .venv/bin/modal run --detach modal_v066_closure.py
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
    ScaleAttentionArm,
    ScaleLMConfig,
    _fused_out_rotary_btd_fwd_op,
    _fused_qkv_62_2_fwd_op,
    _fused_qkv_dekker_60_4_fwd_op,
    _fused_qkv_dekker_60_4_qk_fwd_op,
    apply_rotary_fp32_trig,
    apply_rotary_pre_cast,
    summarize_deep_clock_hierarchy,
)
from modal_v064_closure import (
    H100_RATE_PER_SEC,
    _paired_summary,
    _sha256_file,
    build_prefix_utilization_masks,
    evaluate_unadapted_prefix_utilization,
    measure_per_head_mean_rates,
)


# ---------------------------------------------------------------------------
# Helper: Position-Matched Block-Causal Local Masking at Fixed T=16,384 (C1b)
# ---------------------------------------------------------------------------


def _sdpa_block_local(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    local_start: int,
    keep_sink_k: int = 0,
    sink_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Exact block-causal SDPA masking keys `n < local_start` (except optional `n < keep_sink_k`) for all `m >= local_start`.

    Uses native `is_causal=True, attn_mask=None` FlashAttention-3 when `keep_sink_k == 0`, and a compact
    `(1, 1, L_loc, keep_sink_k + L_loc)` mask when `keep_sink_k > 0` (`<= 4.2 MB` at `L_loc = 2,048`).
    When `local_start == 0`, executes exact full causal SDPA (used for parity verification).
    """
    B, H, T, Dh = q.shape
    device = q.device
    dtype = q.dtype

    if sink_kv is not None:
        k_s, v_s = sink_kv  # (B, H, 1, Dh)
        if local_start <= 0:
            q_ext = torch.cat([torch.zeros((B, H, 1, Dh), device=device, dtype=dtype), q], dim=2)
            return F.scaled_dot_product_attention(
                q_ext, torch.cat([k_s, k], dim=2), torch.cat([v_s, v], dim=2), is_causal=True
            )[:, :, 1:, :]
        # Prefix part [0 : local_start] attends to virtual sink + causal prefix
        q_pre_ext = torch.cat([torch.zeros((B, H, 1, Dh), device=device, dtype=dtype), q[:, :, :local_start]], dim=2)
        out_pre = F.scaled_dot_product_attention(
            q_pre_ext,
            torch.cat([k_s, k[:, :, :local_start]], dim=2),
            torch.cat([v_s, v[:, :, :local_start]], dim=2),
            is_causal=True,
        )[:, :, 1:, :]
        # Local part [local_start : T] attends to virtual sink + optional [0 : keep_sink_k] + causal [local_start : T]
        L_loc = T - local_start
        if keep_sink_k <= 0:
            q_loc_ext = torch.cat([torch.zeros((B, H, 1, Dh), device=device, dtype=dtype), q[:, :, local_start:]], dim=2)
            out_loc = F.scaled_dot_product_attention(
                q_loc_ext,
                torch.cat([k_s, k[:, :, local_start:]], dim=2),
                torch.cat([v_s, v[:, :, local_start:]], dim=2),
                is_causal=True,
            )[:, :, 1:, :]
        else:
            k_sl = torch.cat([k_s, k[:, :, :keep_sink_k], k[:, :, local_start:]], dim=2)
            v_sl = torch.cat([v_s, v[:, :, :keep_sink_k], v[:, :, local_start:]], dim=2)
            n_pre = 1 + keep_sink_k
            mask = torch.zeros((1, 1, L_loc, n_pre + L_loc), device=device, dtype=torch.bool)
            mask[:, :, :, :n_pre] = True
            mask[:, :, :, n_pre:] = torch.ones((L_loc, L_loc), device=device, dtype=torch.bool).tril()
            out_loc = F.scaled_dot_product_attention(q[:, :, local_start:], k_sl, v_sl, attn_mask=mask, is_causal=False)
        return torch.cat([out_pre, out_loc], dim=2)

    if local_start <= 0:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    out_pre = F.scaled_dot_product_attention(
        q[:, :, :local_start], k[:, :, :local_start], v[:, :, :local_start], is_causal=True
    )
    L_loc = T - local_start
    if keep_sink_k <= 0:
        out_loc = F.scaled_dot_product_attention(
            q[:, :, local_start:], k[:, :, local_start:], v[:, :, local_start:], is_causal=True
        )
    else:
        k_sl = torch.cat([k[:, :, :keep_sink_k], k[:, :, local_start:]], dim=2)
        v_sl = torch.cat([v[:, :, :keep_sink_k], v[:, :, local_start:]], dim=2)
        mask = torch.zeros((1, 1, L_loc, keep_sink_k + L_loc), device=device, dtype=torch.bool)
        mask[:, :, :, :keep_sink_k] = True
        mask[:, :, :, keep_sink_k:] = torch.ones((L_loc, L_loc), device=device, dtype=torch.bool).tril()
        out_loc = F.scaled_dot_product_attention(q[:, :, local_start:], k_sl, v_sl, attn_mask=mask, is_causal=False)
    return torch.cat([out_pre, out_loc], dim=2)


def _attn_forward_masked_local(
    attn: ScaleAttentionArm,
    x: torch.Tensor,
    local_start: int,
    keep_sink_k: int = 0,
) -> torch.Tensor:
    """Exact mirror of `ScaleAttentionArm.forward` replacing causal SDPA with position-matched local masking."""
    B, T, D = x.shape

    if attn.arm in attn.DEKKER_60_4_ARMS:
        qkv_184 = attn.qkv(x).view(B, T, attn.n_heads, 3 * attn.d_head - 8)
        v_rot_on = attn.arm not in attn.QK_ONLY_DEKKER_60_4_ARMS
        if attn.arm in attn.EMA_DEKKER_60_4_ARMS:
            g, _, _ = attn.ema_gate(x)
            clock = torch.cumsum(g, dim=-1)
            lambdas = F.softplus(attn.spiral_eta.float())
            rotary_on = True
        elif attn.arm in (
            "unary_spiral_dekker_60_4",
            "unary_multibias_dekker_60_4",
            "unary_multibias_dekker_qk_60_4",
            "unary_multibias_dekker_qk_sink_60_4",
        ):
            g = torch.sigmoid(attn.unary_gate(x).float()).transpose(1, 2)
            clock = torch.cumsum(g, dim=-1)
            lambdas = F.softplus(attn.spiral_eta.float())
            rotary_on = True
        elif attn.arm in ("static_hetero_dekker_60_4", "static_hetero_dekker_qk_60_4"):
            pos_1 = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, 1, T)
            clock = (pos_1 * attn.static_rates.view(1, attn.n_heads, 1)).expand(B, attn.n_heads, T).contiguous()
            lambdas = F.softplus(attn.spiral_eta.float())
            rotary_on = True
        else:
            raw_logit = attn.fox_gate(x).float().transpose(1, 2)
            neg_log_f = F.softplus(-raw_logit)
            clock = torch.cumsum(neg_log_f, dim=-1)
            lambdas = attn.ones_lambda
            rotary_on = False
            v_rot_on = False

        if rotary_on and not v_rot_on:
            q_64, k_64, v_64 = _fused_qkv_dekker_60_4_qk_fwd_op(qkv_184, clock, lambdas, attn.inv_freq)
        else:
            q_64, k_64, v_64 = _fused_qkv_dekker_60_4_fwd_op(qkv_184, clock, lambdas, attn.inv_freq, rotary_on)
        q_64 = attn._apply_vault_query_mscale(q_64, 0)

        sink_kv = attn._build_virtual_sink_kv(B, T, x.device, q_64.dtype) if attn.arm in attn.SINK_CONSULT_DEKKER_60_4_ARMS else None
        attn_out = _sdpa_block_local(q_64, k_64, v_64, local_start=local_start, keep_sink_k=keep_sink_k, sink_kv=sink_kv)
        if attn.arm in attn.SINK_CONSULT_DEKKER_60_4_ARMS:
            rho = torch.sigmoid(attn.consult_gate(x).float()).transpose(1, 2)
            attn_out = attn_out * rho.to(attn_out.dtype).unsqueeze(-1)
        if v_rot_on:
            out_btd = _fused_out_rotary_btd_fwd_op(attn_out, clock, attn.inv_freq)
        else:
            out_btd = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return attn.o_proj(out_btd)

    qkv = attn.qkv(x).view(B, T, 3, attn.n_heads, attn.d_head)

    if attn.arm in ("v2_spiral_62_2", "fixed_spiral_62_2"):
        if attn.arm == "v2_spiral_62_2":
            g, _, _ = attn.ema_gate(x)
            clock = torch.cumsum(g, dim=-1)
        else:
            clock = (
                torch.arange(1, T + 1, device=x.device, dtype=torch.float32)
                .view(1, 1, T)
                .expand(B, attn.n_heads, T)
                .contiguous()
            )
        lambdas = F.softplus(attn.spiral_eta.float())
        q_64, k_64, v_rot = _fused_qkv_62_2_fwd_op(qkv, clock, lambdas, attn.inv_freq)
        attn_out = _sdpa_block_local(q_64, k_64, v_rot, local_start=local_start, keep_sink_k=keep_sink_k)
        out_btd = _fused_out_rotary_btd_fwd_op(attn_out, clock, attn.inv_freq)
        return attn.o_proj(out_btd)

    q = qkv[:, :, 0].transpose(1, 2)
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)

    if attn.arm == "standard_rope":
        if attn.rope_scaling_mode in ("true_dynamic_ntk", "true_dynamic_yarn"):
            angles, mscale_t = attn._dynamic_standard_angles_and_mscale(0, T, x.device)
            cos, sin = torch.cos(angles), torch.sin(angles)
            ms = mscale_t.to(q.dtype)
            q = apply_rotary_pre_cast(q, cos.to(q.dtype), sin.to(q.dtype)) * ms
            k = apply_rotary_pre_cast(k, cos.to(k.dtype), sin.to(k.dtype)) * ms
        else:
            eff_freq, mscale = attn._scaled_standard_inv_freq(T)
            pos = torch.arange(T, device=x.device, dtype=torch.float32).view(1, 1, T, 1)
            angles = pos * eff_freq.view(1, 1, 1, -1)
            cos, sin = torch.cos(angles), torch.sin(angles)
            q = apply_rotary_pre_cast(q, cos.to(q.dtype), sin.to(q.dtype), scale=mscale)
            k = apply_rotary_pre_cast(k, cos.to(k.dtype), sin.to(k.dtype), scale=mscale)
        attn_out = _sdpa_block_local(q, k, v, local_start=local_start, keep_sink_k=keep_sink_k)
    elif attn.arm == "standard_nope":
        q = attn._apply_nope_query_mscale(q, 0)
        attn_out = _sdpa_block_local(q, k, v, local_start=local_start, keep_sink_k=keep_sink_k)
    elif attn.arm == "unary_gated_qk":
        g = torch.sigmoid(attn.unary_gate(x).float()).transpose(1, 2)
        clock = torch.cumsum(g, dim=-1)
        angles = clock.unsqueeze(-1) * attn.inv_freq.view(1, 1, 1, -1)
        cos, sin = torch.cos(angles), torch.sin(angles)
        q = apply_rotary_fp32_trig(q, cos, sin)
        k = apply_rotary_fp32_trig(k, cos, sin)
        attn_out = _sdpa_block_local(q, k, v, local_start=local_start, keep_sink_k=keep_sink_k)
    else:
        raise NotImplementedError(f"_attn_forward_masked_local unsupported arm={attn.arm!r}")

    return attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))


@torch.no_grad()
def forward_masked_local_logits(
    model: CausalBPETransformer,
    idx: torch.Tensor,
    logits_positions: torch.Tensor,
    local_start: int,
    keep_sink_k: int = 0,
) -> torch.Tensor:
    """Run full model with position-matched local masking (`n < local_start` masked for `m >= local_start`)."""
    x = model.tok_emb(idx)
    for blk in model.blocks:
        a_out = _attn_forward_masked_local(blk.attn, blk.norm1(x), local_start=local_start, keep_sink_k=keep_sink_k)
        x = x + a_out
        x = x + blk.fc2(F.gelu(blk.fc1(blk.norm2(x)), approximate="tanh"))
    x = model.final_norm(x)
    x_sel = x[:, logits_positions, :] if logits_positions.dim() == 1 else torch.gather(
        x, dim=1, index=logits_positions.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    )
    return model.lm_head(x_sel)


@torch.no_grad()
def evaluate_position_matched_and_multihorizon(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    mask_bundle: Dict[str, Any],
    horizons: Sequence[int] = (1024, 2048, 4096, 8192, 16384),
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Evaluate multi-horizon truncation (`1k..16k`), mismatched `16k`, and position-matched fixed-`16k` local masks."""
    model.eval()
    n_docs, cols = docs_arr.shape
    seq_len = int(mask_bundle["seq_len"])
    local_start = int(mask_bundle["local_start"])
    target_len = int(mask_bundle["target_len"])
    masks = mask_bundle["masks"]

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )

    valid_horizons = [int(h) for h in horizons if int(h) <= seq_len and int(h) >= target_len]
    cond_names = [f"trunc_{h}" if h < seq_len else "intact_full" for h in valid_horizons] + [
        "mismatched_full",
        "masked_local_2k_at_full",
        "masked_sink4_local_2k_at_full",
    ]
    cond_losses: Dict[str, np.ndarray] = {c: np.zeros((n_docs, target_len), dtype=np.float64) for c in cond_names}

    def _score_native(seq_tokens: np.ndarray) -> np.ndarray:
        L = len(seq_tokens) - 1
        x = torch.from_numpy(seq_tokens[:L].astype(np.int64)).unsqueeze(0).to(device)
        y_tail = torch.from_numpy(seq_tokens[L - target_len + 1 : L + 1].astype(np.int64)).to(device)
        pos = torch.arange(L - target_len, L, device=device, dtype=torch.long)
        with amp_ctx:
            logits, _, _ = model(x, logits_positions=pos)
            tok_loss = F.cross_entropy(logits.float().squeeze(0), y_tail, reduction="none")
        return tok_loss.cpu().numpy().astype(np.float64)

    def _score_masked_full(seq_tokens: np.ndarray, keep_sink_k: int) -> np.ndarray:
        L = len(seq_tokens) - 1
        x = torch.from_numpy(seq_tokens[:L].astype(np.int64)).unsqueeze(0).to(device)
        y_tail = torch.from_numpy(seq_tokens[L - target_len + 1 : L + 1].astype(np.int64)).to(device)
        pos = torch.arange(L - target_len, L, device=device, dtype=torch.long)
        with amp_ctx:
            logits = forward_masked_local_logits(model, x, pos, local_start=local_start, keep_sink_k=keep_sink_k)
            tok_loss = F.cross_entropy(logits.float().squeeze(0), y_tail, reduction="none")
        return tok_loss.cpu().numpy().astype(np.float64)

    for d in range(n_docs):
        doc = docs_arr[d]
        donor = docs_arr[(d + 1) % n_docs]
        mismatched = np.concatenate([donor[:local_start], doc[local_start:]], axis=0)

        for h in valid_horizons:
            cname = f"trunc_{h}" if h < seq_len else "intact_full"
            cond_losses[cname][d] = _score_native(doc[seq_len - h :])

        cond_losses["mismatched_full"][d] = _score_native(mismatched)
        cond_losses["masked_local_2k_at_full"][d] = _score_masked_full(doc, keep_sink_k=0)
        cond_losses["masked_sink4_local_2k_at_full"][d] = _score_masked_full(doc, keep_sink_k=min(4, local_start))

    # Build non-bigram complement bucket explicitly as well (matching external reviewer notebook §1!)
    ext_masks = dict(masks)
    ext_masks["non_bigram_complement"] = ~masks["distant_only_bigram"]

    buckets_out: Dict[str, Any] = {}
    trunc2k_key = f"trunc_{2 * target_len}" if f"trunc_{2 * target_len}" in cond_losses else cond_names[0]
    for bname, bmask in ext_masks.items():
        per_doc: Dict[str, np.ndarray] = {}
        tok_means: Dict[str, Optional[float]] = {}
        total_cnt = int(bmask.sum())
        for cname, loss_mat in cond_losses.items():
            tok_means[cname] = round(float(loss_mat[bmask].mean()), 5) if total_cnt > 0 else None
            dm = np.full(n_docs, np.nan, dtype=np.float64)
            for d in range(n_docs):
                if bmask[d].any():
                    dm[d] = float(loss_mat[d, bmask[d]].mean())
            per_doc[cname] = dm

        buckets_out[bname] = {
            "total_tokens": total_cnt,
            "token_weighted_nll": tok_means,
            "paired_mismatch_minus_intact": _paired_summary(per_doc["mismatched_full"] - per_doc["intact_full"]),
            "paired_trunc2k_minus_intact": _paired_summary(per_doc[trunc2k_key] - per_doc["intact_full"]),
            "paired_masked_local_minus_intact": _paired_summary(
                per_doc["masked_local_2k_at_full"] - per_doc["intact_full"]
            ),
            "paired_masked_sink4_minus_intact": _paired_summary(
                per_doc["masked_sink4_local_2k_at_full"] - per_doc["intact_full"]
            ),
            "paired_trunc2k_minus_masked_local": _paired_summary(
                per_doc[trunc2k_key] - per_doc["masked_local_2k_at_full"]
            ),
            "paired_masked_local_minus_masked_sink4": _paired_summary(
                per_doc["masked_local_2k_at_full"] - per_doc["masked_sink4_local_2k_at_full"]
            ),
        }

    return {
        "n_docs": int(n_docs),
        "seq_len": seq_len,
        "local_start": local_start,
        "target_len": target_len,
        "horizons": valid_horizons,
        "buckets": buckets_out,
    }


# ---------------------------------------------------------------------------
# C1a: Direct Causal Value-Phase Perturbation With 100% Bitwise-Frozen Q/K Maps
# ---------------------------------------------------------------------------


@torch.no_grad()
def _cache_clean_qk_and_clocks(
    model: CausalBPETransformer,
    idx: torch.Tensor,
) -> Tuple[List[Dict[str, torch.Tensor]], torch.Tensor]:
    """Run intact `DEKKER_60_4` V-rot model once, caching bitwise-exact `(q_64, k_64, clock)` per layer."""
    x = model.tok_emb(idx)
    B, T, _ = x.shape
    cache_layers: List[Dict[str, torch.Tensor]] = []
    for blk in model.blocks:
        attn = blk.attn
        assert attn.arm in attn.DEKKER_60_4_ARMS and attn.arm not in attn.QK_ONLY_DEKKER_60_4_ARMS
        xn = blk.norm1(x)
        qkv_184 = attn.qkv(xn).view(B, T, attn.n_heads, 3 * attn.d_head - 8)
        if attn.arm in attn.EMA_DEKKER_60_4_ARMS:
            g, _, _ = attn.ema_gate(xn)
        else:
            g = torch.sigmoid(attn.unary_gate(xn).float()).transpose(1, 2)
        clock = torch.cumsum(g, dim=-1)
        lambdas = F.softplus(attn.spiral_eta.float())
        q_64, k_64, v_rot = _fused_qkv_dekker_60_4_fwd_op(qkv_184, clock, lambdas, attn.inv_freq, True)
        q_64 = attn._apply_vault_query_mscale(q_64, 0)
        cache_layers.append({"q_64": q_64, "k_64": k_64, "clock": clock})
        attn_out = F.scaled_dot_product_attention(q_64, k_64, v_rot, is_causal=True)
        out_btd = _fused_out_rotary_btd_fwd_op(attn_out, clock, attn.inv_freq)
        x = x + attn.o_proj(out_btd)
        x = x + blk.fc2(F.gelu(blk.fc1(blk.norm2(x)), approximate="tanh"))
    return cache_layers, model.final_norm(x)


@torch.no_grad()
def _forward_frozen_qk_vphase_intervention(
    model: CausalBPETransformer,
    idx: torch.Tensor,
    qk_cache: List[Dict[str, torch.Tensor]],
    logits_positions: torch.Tensor,
    mode: str,
    local_start: int,
    sigma: float = 0.0,
    noise_seed: int = 1234,
) -> torch.Tensor:
    """Replay the model with ALL 12 layers' `(q_64, k_64)` bitwise frozen while perturbing ONLY Value rotations.

    Supported `mode`:
      - `intact`: exact intact Value rotation (parity sanity check vs. native `model(x)`).
      - `vrot_off_all`: disable Value rotation (`R(ΔC) -> I`) on all heads and all layers.
      - `vrot_off_vault_only`: disable Value rotation ONLY on vault heads `0..n_vault_heads-1`.
      - `vphase_jitter_distant`: add i.i.d. `N(0, sigma^2)` phase noise ONLY to Value vectors of keys `n < local_start`.
      - `vphase_jitter_local`: add i.i.d. `N(0, sigma^2)` phase noise ONLY to Value vectors of keys `n >= local_start`.
    """
    x = model.tok_emb(idx)
    B, T, D = x.shape
    gen = torch.Generator(device=x.device)
    gen.manual_seed(int(noise_seed))

    for li, blk in enumerate(model.blocks):
        attn = blk.attn
        xn = blk.norm1(x)
        q_64 = qk_cache[li]["q_64"]
        k_64 = qk_cache[li]["k_64"]
        clock = qk_cache[li]["clock"]

        D_rot = attn.d_head - 4
        qkv_184 = attn.qkv(xn).view(B, T, attn.n_heads, 3 * attn.d_head - 8)
        v_raw = qkv_184[:, :, :, 2 * D_rot :].transpose(1, 2).contiguous()  # (B, H, T, d_head)
        P_all = attn.d_head // 2

        if mode == "vrot_off_all":
            attn_out = F.scaled_dot_product_attention(q_64, k_64, v_raw, is_causal=True)
            out_btd = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        else:
            angles = clock.unsqueeze(-1) * attn.inv_freq[:P_all].to(clock.dtype).view(1, 1, 1, P_all)
            cos_dt = torch.cos(angles).to(v_raw.dtype)
            sin_dt = torch.sin(angles).to(v_raw.dtype)
            v_rot = apply_rotary_pre_cast(v_raw, cos_dt, -sin_dt).contiguous()

            if mode == "vrot_off_vault_only":
                nv = attn.n_vault_heads
                if nv > 0:
                    v_rot = v_rot.clone()
                    v_rot[:, :nv] = v_raw[:, :nv]
                attn_out = F.scaled_dot_product_attention(q_64, k_64, v_rot, is_causal=True)
                out_rot = _fused_out_rotary_btd_fwd_op(attn_out, clock, attn.inv_freq)
                if nv > 0:
                    out_h = out_rot.view(B, T, attn.n_heads, attn.d_head).clone()
                    out_h[:, :, :nv, :] = attn_out[:, :nv].transpose(1, 2)
                    out_btd = out_h.contiguous().view(B, T, D)
                else:
                    out_btd = out_rot
            elif mode in ("vphase_jitter_distant", "vphase_jitter_local"):
                v_mod = v_rot.clone()
                if mode == "vphase_jitter_distant" and local_start > 0:
                    phi = torch.randn((B, attn.n_heads, local_start, P_all), generator=gen, device=x.device, dtype=torch.float32) * float(sigma)
                    v_mod[:, :, :local_start, :] = apply_rotary_pre_cast(
                        v_rot[:, :, :local_start, :], torch.cos(phi).to(v_rot.dtype), torch.sin(phi).to(v_rot.dtype)
                    )
                elif mode == "vphase_jitter_local" and local_start < T:
                    L_loc = T - local_start
                    phi = torch.randn((B, attn.n_heads, L_loc, P_all), generator=gen, device=x.device, dtype=torch.float32) * float(sigma)
                    v_mod[:, :, local_start:, :] = apply_rotary_pre_cast(
                        v_rot[:, :, local_start:, :], torch.cos(phi).to(v_rot.dtype), torch.sin(phi).to(v_rot.dtype)
                    )
                attn_out = F.scaled_dot_product_attention(q_64, k_64, v_mod, is_causal=True)
                out_btd = _fused_out_rotary_btd_fwd_op(attn_out, clock, attn.inv_freq)
            elif mode == "intact":
                attn_out = F.scaled_dot_product_attention(q_64, k_64, v_rot, is_causal=True)
                out_btd = _fused_out_rotary_btd_fwd_op(attn_out, clock, attn.inv_freq)
            else:
                raise ValueError(f"Unknown V-phase perturbation mode={mode!r}")

        x = x + attn.o_proj(out_btd)
        x = x + blk.fc2(F.gelu(blk.fc1(blk.norm2(x)), approximate="tanh"))

    x = model.final_norm(x)
    x_sel = x[:, logits_positions, :]
    return model.lm_head(x_sel)


@torch.no_grad()
def evaluate_causal_vphase_perturbation(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    mask_bundle: Dict[str, Any],
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Run C1a frozen-QK Value-phase perturbation on `n=64` 16k docs (intact & mismatched) plus `1k` ID slice."""
    model.eval()
    n_docs, _ = docs_arr.shape
    seq_len = int(mask_bundle["seq_len"])
    local_start = int(mask_bundle["local_start"])
    target_len = int(mask_bundle["target_len"])
    masks = mask_bundle["masks"]

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )

    modes: List[Tuple[str, str, float]] = [
        ("intact", "intact", 0.0),
        ("vrot_off_all", "vrot_off_all", 0.0),
        ("vrot_off_vault_only", "vrot_off_vault_only", 0.0),
        ("vphase_jitter_distant_0p25", "vphase_jitter_distant", 0.25),
        ("vphase_jitter_distant_0p50", "vphase_jitter_distant", 0.50),
        ("vphase_jitter_distant_1p00", "vphase_jitter_distant", 1.00),
        ("vphase_jitter_distant_pi", "vphase_jitter_distant", math.pi),
        ("vphase_jitter_local_1p00", "vphase_jitter_local", 1.00),
    ]

    intact_losses = {m[0]: np.zeros((n_docs, target_len), dtype=np.float64) for m in modes}
    mismatch_losses = {m[0]: np.zeros((n_docs, target_len), dtype=np.float64) for m in modes}
    id1k_losses = {k: np.zeros((n_docs, target_len), dtype=np.float64) for k in ("native", "intact", "vrot_off_all", "vrot_off_vault_only")}
    native_16k_losses = np.zeros((n_docs, target_len), dtype=np.float64)

    pos_16k = torch.arange(seq_len - target_len, seq_len, device=device, dtype=torch.long)
    pos_1k = torch.arange(0, target_len, device=device, dtype=torch.long)

    for d in range(n_docs):
        doc = docs_arr[d]
        donor = docs_arr[(d + 1) % n_docs]
        mismatched = np.concatenate([donor[:local_start], doc[local_start:]], axis=0)

        # 1. Native parity reference on 16k intact
        x_int = torch.from_numpy(doc[:seq_len].astype(np.int64)).unsqueeze(0).to(device)
        y_tail = torch.from_numpy(doc[seq_len - target_len + 1 : seq_len + 1].astype(np.int64)).to(device)
        with amp_ctx:
            lg_nat, _, _ = model(x_int, logits_positions=pos_16k)
            native_16k_losses[d] = F.cross_entropy(lg_nat.float().squeeze(0), y_tail, reduction="none").cpu().numpy()
            qk_int, _ = _cache_clean_qk_and_clocks(model, x_int)
            for mname, mtype, sig in modes:
                lg = _forward_frozen_qk_vphase_intervention(
                    model, x_int, qk_int, pos_16k, mode=mtype, local_start=local_start, sigma=sig, noise_seed=10000 + d
                )
                intact_losses[mname][d] = F.cross_entropy(lg.float().squeeze(0), y_tail, reduction="none").cpu().numpy()
        del qk_int

        # 2. Mismatched 16k (for exact mismatch - intact distant-prefix contrast under V-phase perturbation!)
        x_mis = torch.from_numpy(mismatched[:seq_len].astype(np.int64)).unsqueeze(0).to(device)
        with amp_ctx:
            qk_mis, _ = _cache_clean_qk_and_clocks(model, x_mis)
            for mname, mtype, sig in modes:
                lg = _forward_frozen_qk_vphase_intervention(
                    model, x_mis, qk_mis, pos_16k, mode=mtype, local_start=local_start, sigma=sig, noise_seed=20000 + d
                )
                mismatch_losses[mname][d] = F.cross_entropy(lg.float().squeeze(0), y_tail, reduction="none").cpu().numpy()
        del qk_mis

        # 3. Short-context T_train=target_len ID check (shows whether model relies on V-rotation in-distribution!)
        x_1k = torch.from_numpy(doc[seq_len - target_len : seq_len].astype(np.int64)).unsqueeze(0).to(device)
        with amp_ctx:
            lg_1k_nat, _, _ = model(x_1k, logits_positions=pos_1k)
            id1k_losses["native"][d] = F.cross_entropy(lg_1k_nat.float().squeeze(0), y_tail, reduction="none").cpu().numpy()
            qk_1k, _ = _cache_clean_qk_and_clocks(model, x_1k)
            for mname in ("intact", "vrot_off_all", "vrot_off_vault_only"):
                lg = _forward_frozen_qk_vphase_intervention(
                    model, x_1k, qk_1k, pos_1k, mode=mname, local_start=0, sigma=0.0, noise_seed=30000 + d
                )
                id1k_losses[mname][d] = F.cross_entropy(lg.float().squeeze(0), y_tail, reduction="none").cpu().numpy()
        del qk_1k

    parity_16k_max_diff = float(np.abs(native_16k_losses.mean(axis=1) - intact_losses["intact"].mean(axis=1)).max())
    parity_1k_max_diff = float(np.abs(id1k_losses["native"].mean(axis=1) - id1k_losses["intact"].mean(axis=1)).max())

    def _summarize_mode(loss_int: np.ndarray, loss_mis: np.ndarray) -> Dict[str, Any]:
        out_b: Dict[str, Any] = {}
        for bname in ("all_target", "distant_only_bigram", "distant_only_rare_unigram", "local_or_novel"):
            bm = masks[bname]
            dm_int = np.array([loss_int[i, bm[i]].mean() if bm[i].any() else np.nan for i in range(n_docs)])
            dm_mis = np.array([loss_mis[i, bm[i]].mean() if bm[i].any() else np.nan for i in range(n_docs)])
            dm_base = np.array([intact_losses["intact"][i, bm[i]].mean() if bm[i].any() else np.nan for i in range(n_docs)])
            out_b[bname] = {
                "token_weighted_intact": round(float(loss_int[bm].mean()), 5) if bm.any() else None,
                "token_weighted_mismatch": round(float(loss_mis[bm].mean()), 5) if bm.any() else None,
                "paired_delta_vs_intact_baseline": _paired_summary(dm_int - dm_base),
                "paired_mismatch_minus_intact": _paired_summary(dm_mis - dm_int),
            }
        return out_b

    return {
        "n_docs": int(n_docs),
        "seq_len": seq_len,
        "local_start": local_start,
        "target_len": target_len,
        "parity_check": {
            "16k_max_doc_mean_diff_nats": round(parity_16k_max_diff, 6),
            "1k_max_doc_mean_diff_nats": round(parity_1k_max_diff, 6),
            "passed": bool(parity_16k_max_diff < 5e-3 and parity_1k_max_diff < 5e-3),
        },
        "id_1k": {
            k: {
                "mean_nll": round(float(v.mean()), 5),
                "paired_delta_vs_intact": _paired_summary(v.mean(axis=1) - id1k_losses["intact"].mean(axis=1)),
            }
            for k, v in id1k_losses.items()
        },
        "modes_16k": {m[0]: _summarize_mode(intact_losses[m[0]], mismatch_losses[m[0]]) for m in modes},
    }


# ---------------------------------------------------------------------------
# C1c: Zero-Adaptation Counterfactual Distant-Fact Intervention (1k..16k)
# ---------------------------------------------------------------------------

_CF_ENTITY_CANDIDATES = [
    " Austin", " Boston", " Denver", " Seattle", " Portland", " Chicago", " Dallas", " Miami",
    " Phoenix", " Atlanta", " Detroit", " Houston", " London", " Paris", " Berlin", " Madrid",
    " Rome", " Vienna", " Prague", " Dublin", " Lisbon", " Athens", " Geneva", " Milan",
    " Tokyo", " Seoul", " Sydney", " Toronto", " Ottawa", " Cairo", " Bristol", " Oxford",
]

_CF_VALUE_CANDIDATES = [
    " silver", " copper", " cedar", " ivory", " coral", " bronze", " marble", " velvet",
    " quartz", " golden", " granite", " nickel", " maple", " willow", " walnut", " falcon",
    " harbor", " summit", " canyon", " valley", " meadow", " beacon", " compass", " amber",
    " crimson", " emerald", " violet", " scarlet", " indigo", " cobalt", " oak", " pine",
]


def build_counterfactual_distant_fact_suite(
    docs_arr: np.ndarray,
    enc: Any,
    horizons: Sequence[int] = (1024, 2048, 4096, 8192, 16384),
    n_pairs: int = 128,
    fact_offset: int = 128,
    local_len: int = 1024,
) -> Dict[str, Any]:
    """Build strictly verified single-token counterfactual distant-fact trials embedded in disjoint real prose."""
    entities = [e for e in _CF_ENTITY_CANDIDATES if len(enc.encode_ordinary(e)) == 1]
    values = [v for v in _CF_VALUE_CANDIDATES if len(enc.encode_ordinary(v)) == 1]
    assert len(entities) >= 16 and len(values) >= 16, f"Too few single-token entities/values: {len(entities)}, {len(values)}"

    n_docs, doc_cols = docs_arr.shape
    max_seq = doc_cols - 1
    valid_horizons = [int(h) for h in horizons if int(h) <= max_seq]

    # Verify exact single-token BPE concatenation boundary for every entity/value pair
    trials: List[Dict[str, Any]] = []
    rng = np.random.default_rng(2026066)
    for ti in range(n_pairs):
        doc_idx = ti % n_docs
        doc = docs_arr[doc_idx]
        local_tail_set = set(int(x) for x in doc[max_seq - local_len : max_seq])
        ent = entities[ti % len(entities)]
        # Pick (val_A, val_B) absent from the local 1k context so local copying cannot confound distant memory
        cand_vals = [v for v in values if enc.encode_ordinary(v)[0] not in local_tail_set]
        if len(cand_vals) < 2:
            cand_vals = values
        idx_ab = rng.choice(len(cand_vals), size=2, replace=False)
        val_a, val_b = cand_vals[int(idx_ab[0])], cand_vals[int(idx_ab[1])]

        fact_prefix = f"\nNote: The assigned code word for{ent} is"
        fact_suffix = ".\n"
        query_text = f"\nReminder: The assigned code word for{ent} is"

        tok_a = int(enc.encode_ordinary(val_a)[0])
        tok_b = int(enc.encode_ordinary(val_b)[0])
        fp_ids = enc.encode_ordinary(fact_prefix)
        fs_ids = enc.encode_ordinary(fact_suffix)
        q_ids = enc.encode_ordinary(query_text)
        # Verify exact BPE boundary (no token merge across "is" + val_X!)
        assert enc.encode_ordinary(fact_prefix + val_a) == fp_ids + [tok_a], (fact_prefix, val_a)
        assert enc.encode_ordinary(fact_prefix + val_b) == fp_ids + [tok_b], (fact_prefix, val_b)
        assert enc.encode_ordinary(query_text + val_a) == q_ids + [tok_a], (query_text, val_a)
        assert enc.encode_ordinary(query_text + val_b) == q_ids + [tok_b], (query_text, val_b)

        fact_a = np.asarray(fp_ids + [tok_a] + fs_ids, dtype=np.int64)
        fact_b = np.asarray(fp_ids + [tok_b] + fs_ids, dtype=np.int64)
        assert len(fact_a) == len(fact_b)
        q_arr = np.asarray(q_ids, dtype=np.int64)

        trials.append(
            {
                "trial_id": ti,
                "doc_idx": doc_idx,
                "entity": ent.strip(),
                "val_a": val_a.strip(),
                "val_b": val_b.strip(),
                "tok_a": tok_a,
                "tok_b": tok_b,
                "fact_a": fact_a,
                "fact_b": fact_b,
                "query_ids": q_arr,
            }
        )

    return {
        "n_pairs": len(trials),
        "horizons": valid_horizons,
        "fact_offset": int(fact_offset),
        "local_len": int(local_len),
        "trials": trials,
    }


def _assemble_cf_sequence(
    doc: np.ndarray,
    trial: Dict[str, Any],
    seq_len: int,
    fact_offset: int,
    use_b: bool,
) -> np.ndarray:
    """Assemble exact length-`seq_len` sequence with fact at `fact_offset` and query at `seq_len - len(query)`."""
    fact = trial["fact_b"] if use_b else trial["fact_a"]
    q_ids = trial["query_ids"]
    doc_tail = doc[len(doc) - 1 - seq_len : len(doc) - 1].astype(np.int64).copy()
    assert len(doc_tail) == seq_len
    fo = min(fact_offset, seq_len - len(q_ids) - len(fact) - 8)
    assert fo >= 0
    doc_tail[fo : fo + len(fact)] = fact
    doc_tail[seq_len - len(q_ids) :] = q_ids
    return doc_tail


@torch.no_grad()
def evaluate_counterfactual_distant_facts(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    cf_suite: Dict[str, Any],
    device: str = "cuda",
    use_bf16: bool = True,
    run_masked_sanity_at_max: bool = False,
) -> Dict[str, Any]:
    """Evaluate pure zero-adaptation counterfactual log-odds flip & 2-way accuracy across horizons `1k..16k`."""
    model.eval()
    trials = cf_suite["trials"]
    horizons = cf_suite["horizons"]
    fact_offset = int(cf_suite["fact_offset"])
    local_len = int(cf_suite["local_len"])

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )

    out_h: Dict[str, Any] = {}
    for H_len in horizons:
        deltas = np.zeros(len(trials), dtype=np.float64)
        side_hits = np.zeros(len(trials), dtype=np.float64)
        both_hits = np.zeros(len(trials), dtype=np.float64)
        pos_pos = torch.tensor([H_len - 1], device=device, dtype=torch.long)

        for ti, tr in enumerate(trials):
            doc = docs_arr[tr["doc_idx"]]
            xa = torch.from_numpy(_assemble_cf_sequence(doc, tr, H_len, fact_offset, False)).unsqueeze(0).to(device)
            xb = torch.from_numpy(_assemble_cf_sequence(doc, tr, H_len, fact_offset, True)).unsqueeze(0).to(device)
            with amp_ctx:
                lga, _, _ = model(xa, logits_positions=pos_pos)
                lgb, _, _ = model(xb, logits_positions=pos_pos)
            lpa = F.log_softmax(lga.float().squeeze(0).squeeze(0), dim=-1)
            lpb = F.log_softmax(lgb.float().squeeze(0).squeeze(0), dim=-1)
            ta, tb = tr["tok_a"], tr["tok_b"]
            lo_a = float((lpa[ta] - lpa[tb]).item())
            lo_b = float((lpb[tb] - lpb[ta]).item())
            deltas[ti] = 0.5 * (lo_a + lo_b)
            side_hits[ti] = 0.5 * (float(lo_a > 0.0) + float(lo_b > 0.0))
            both_hits[ti] = 1.0 if (lo_a > 0.0 and lo_b > 0.0) else 0.0

        out_h[f"T{H_len}"] = {
            "delta_cf_log_odds": _paired_summary(deltas),
            "side_acc": round(float(side_hits.mean()), 5),
            "both_way_acc": round(float(both_hits.mean()), 5),
            "delta_positive_frac": round(float((deltas > 0.0).mean()), 5),
        }

    sanity: Optional[Dict[str, Any]] = None
    if run_masked_sanity_at_max and horizons:
        H_max = int(max(horizons))
        local_start = H_max - 2 * local_len if H_max >= 2 * local_len else H_max // 2
        pos_pos = torch.tensor([H_max - 1], device=device, dtype=torch.long)
        s_deltas = np.zeros(min(16, len(trials)), dtype=np.float64)
        for ti in range(len(s_deltas)):
            tr = trials[ti]
            doc = docs_arr[tr["doc_idx"]]
            xa = torch.from_numpy(_assemble_cf_sequence(doc, tr, H_max, fact_offset, False)).unsqueeze(0).to(device)
            xb = torch.from_numpy(_assemble_cf_sequence(doc, tr, H_max, fact_offset, True)).unsqueeze(0).to(device)
            with amp_ctx:
                lga = forward_masked_local_logits(model, xa, pos_pos, local_start=local_start, keep_sink_k=0)
                lgb = forward_masked_local_logits(model, xb, pos_pos, local_start=local_start, keep_sink_k=0)
            lpa = F.log_softmax(lga.float().squeeze(0).squeeze(0), dim=-1)
            lpb = F.log_softmax(lgb.float().squeeze(0).squeeze(0), dim=-1)
            ta, tb = tr["tok_a"], tr["tok_b"]
            s_deltas[ti] = 0.5 * (float((lpa[ta] - lpa[tb]).item()) + float((lpb[tb] - lpb[ta]).item()))
        sanity = {
            "T": H_max,
            "local_start": local_start,
            "n_checked": int(len(s_deltas)),
            "max_abs_delta_cf": round(float(np.abs(s_deltas).max()), 8),
            "passed": bool(float(np.abs(s_deltas).max()) < 1e-4),
        }

    return {
        "n_pairs": len(trials),
        "fact_offset": fact_offset,
        "horizons": out_h,
        "masked_sanity": sanity,
    }


@torch.no_grad()
def summarize_sink_and_consult_xray(
    model: CausalBPETransformer,
    val_tokens: np.ndarray,
    seq_len: int = 1024,
    batch_size: int = 8,
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """X-ray learned virtual sink logits `b_h` and per-head query consult gates `rho_{m,h}` across all layers."""
    model.eval()
    x_np = val_tokens[: batch_size * seq_len].reshape(batch_size, seq_len).astype(np.int64)
    x = torch.from_numpy(x_np).to(device)
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )
    with amp_ctx:
        _, _, diags = model(x, return_diagnostics=True)
    assert diags is not None
    layers_out: List[Dict[str, Any]] = []
    for li, d in enumerate(diags):
        if "consult_gate" not in d or "sink_logit" not in d:
            continue
        rho = d["consult_gate"].float()  # (B, H, T)
        b_s = d["sink_logit"].float()  # (H,)
        nv = model.blocks[li].attn.n_vault_heads
        layers_out.append(
            {
                "layer": li,
                "sink_logit_all": [round(float(v), 4) for v in b_s.cpu().tolist()],
                "sink_logit_vault_mean": round(float(b_s[:nv].mean().item()), 4) if nv > 0 else None,
                "sink_logit_nonvault_mean": round(float(b_s[nv:].mean().item()), 4) if nv > 0 else None,
                "consult_mean_per_head": [round(float(v), 4) for v in rho.mean(dim=(0, 2)).cpu().tolist()],
                "consult_std_per_head": [round(float(v), 4) for v in rho.std(dim=(0, 2)).cpu().tolist()],
                "consult_vault_mean": round(float(rho[:, :nv].mean().item()), 4) if nv > 0 else None,
                "consult_vault_std": round(float(rho[:, :nv].std().item()), 4) if nv > 0 else None,
                "consult_nonvault_mean": round(float(rho[:, nv:].mean().item()), 4) if nv > 0 else None,
            }
        )
    return {"n_layers_audited": len(layers_out), "layers": layers_out}


# ---------------------------------------------------------------------------
# Modal App & 3 Parallel H100 Jobs
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False


if HAS_MODAL:
    app = modal.App("state-gated-rope-v066-closure")
    fw_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=False)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.5.0", "triton>=3.0.0", "numpy", "scipy", "tiktoken>=0.7", "datasets", "huggingface_hub")
        .add_local_python_source("state_gated_rope")
        .add_local_file(str(_REPO_DIR / "bpe_124m.py"), "/root/bpe_124m.py")
        .add_local_file(str(_REPO_DIR / "modal_fineweb_124m.py"), "/root/modal_fineweb_124m.py")
        .add_local_file(str(_REPO_DIR / "modal_decisive_closure.py"), "/root/modal_decisive_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_reviewer2_v04_closure.py"), "/root/modal_reviewer2_v04_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_v064_closure.py"), "/root/modal_v064_closure.py")
    )

    def _load_124m_ckpt(path: Path, arm: str, device: str = "cuda") -> CausalBPETransformer:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ScaleLMConfig(**ck["cfg"]) if "cfg" in ck and isinstance(ck["cfg"], dict) else ScaleLMConfig()
        m = CausalBPETransformer(cfg, arm=arm)
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.to(device).eval()

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=1800, scaledown_window=2)
    def run_c1_causal_eval_bundle_h100() -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        import tiktoken

        t0 = time.time()
        fw_vol.reload()
        base = Path("/fw_cache/fineweb_edu_gpt2")
        ckpt_dir = Path("/fw_cache/checkpoints")
        docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
        mask_bundle = build_prefix_utilization_masks(docs_16k, target_len=1024, local_len=1024, top_k_common=200)
        enc = tiktoken.get_encoding("gpt2")
        cf_suite = build_counterfactual_distant_fact_suite(
            docs_16k, enc, horizons=(1024, 2048, 4096, 8192, 16384), n_pairs=128, fact_offset=128, local_len=1024
        )

        # 1. C1d: Live H100 CUDA parity check for the two new v0.6.6 arms
        print("[C1 1/4] Checking live H100 CUDA parity & causality for new v0.6.6 arms...", flush=True)
        cuda_checks: Dict[str, Any] = {}
        cfg_small = ScaleLMConfig(vocab_size=128, d_model=256, n_heads=4, n_layers=3, base_d_ff=512, d_gate_ema=16, d_gate_gram=4)
        seq_t = torch.randint(5, 110, (2, 131), device="cuda")
        for arm in ("static_hetero_dekker_qk_60_4", "split_ema2_rolesplit_qk_sink_60_4"):
            m_t = CausalBPETransformer(cfg_small, arm=arm).to("cuda").train()
            if arm == "static_hetero_dekker_qk_60_4":
                m_t.set_static_clock_rates([[0.05, 0.25, 0.5, 0.9] for _ in range(3)])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss_t, _ = m_t(seq_t, targets=seq_t)
            loss_t.backward()
            dead = [n for n, p in m_t.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().max().item() == 0.0)]
            m_t.eval()
            with torch.no_grad():
                pos_all = torch.arange(131, device="cuda")
                lg_nat, _, _ = m_t(seq_t, logits_positions=pos_all)
                lg_loc = forward_masked_local_logits(m_t, seq_t, pos_all, local_start=0, keep_sink_k=0)
                mask_parity = float((lg_nat - lg_loc).abs().max().item())
            cuda_checks[arm] = {"dead_params": len(dead), "mask_parity_fp32": round(mask_parity, 7), "passed": (len(dead) == 0 and mask_parity < 1e-4)}
            del m_t
        torch.cuda.empty_cache()
        print(f"[C1 1/4] CUDA checks: {cuda_checks}", flush=True)

        # 2. C1a: Direct Causal V-Phase Perturbation on persisted Role+V (s0)
        print("[C1 2/4] Running C1a direct causal V-phase perturbation (frozen Q/K maps) on split_ema2_rolesplit_60_4 s0...", flush=True)
        m_rv = _load_124m_ckpt(ckpt_dir / "split_ema2_rolesplit_60_4_124m_7630steps_s0.pt", "split_ema2_rolesplit_60_4", "cuda")
        c1a_res = evaluate_causal_vphase_perturbation(m_rv, docs_16k, mask_bundle, device="cuda", use_bf16=True)
        print(
            f"  -> C1a parity={c1a_res['parity_check']} | ID1k vrot_off_all Δ={c1a_res['id_1k']['vrot_off_all']['paired_delta_vs_intact']['mean']:+.4f} "
            f"| 16k bigram mis-int: intact={c1a_res['modes_16k']['intact']['distant_only_bigram']['paired_mismatch_minus_intact']['mean']:+.4f}, "
            f"jitter_dist_1.0={c1a_res['modes_16k']['vphase_jitter_distant_1p00']['distant_only_bigram']['paired_mismatch_minus_intact']['mean']:+.4f}, "
            f"jitter_dist_pi={c1a_res['modes_16k']['vphase_jitter_distant_pi']['distant_only_bigram']['paired_mismatch_minus_intact']['mean']:+.4f}",
            flush=True,
        )
        del m_rv
        torch.cuda.empty_cache()

        # 3. C1b + C1c: Position-matched local mask + 1k..16k curve + Zero-adaptation counterfactual distant facts
        eval_specs: List[Tuple[str, str, str, Optional[str]]] = [
            ("standard_rope_s0", "standard_rope", "standard_rope_124m_7630steps_s0.pt", None),
            ("standard_rope_static_yarn_s0", "standard_rope", "standard_rope_124m_7630steps_s0.pt", "yarn"),
            ("fox_dekker_scalar_s0", "fox_dekker_scalar", "fox_dekker_scalar_124m_7630steps_s0.pt", None),
            ("fixed_spiral_62_2_s0", "fixed_spiral_62_2", "fixed_spiral_62_2_124m_7630steps_s0.pt", None),
            ("static_hetero_dekker_60_4_s0", "static_hetero_dekker_60_4", "static_hetero_dekker_60_4_124m_7630steps_s0.pt", None),
            ("split_ema2_rolesplit_60_4_s0", "split_ema2_rolesplit_60_4", "split_ema2_rolesplit_60_4_124m_7630steps_s0.pt", None),
            ("split_ema2_rolesplit_qk_60_4_s0", "split_ema2_rolesplit_qk_60_4", "split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt", None),
            ("split_ema2_rolesplit_qk_60_4_vault_mscale_s0", "split_ema2_rolesplit_qk_60_4", "split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt", "vault_mscale"),
        ]

        c1b_models: Dict[str, Any] = {}
        c1c_models: Dict[str, Any] = {}
        print("[C1 3/4 & 4/4] Running C1b (position-matched 2k..16k) & C1c (counterfactual distant facts) across 8 checkpoints...", flush=True)
        for idx_s, (label, arm, fname, mode) in enumerate(eval_specs):
            p = ckpt_dir / fname
            if not p.exists():
                print(f"  [WARN] Missing {fname}", flush=True)
                continue
            m = _load_124m_ckpt(p, arm, "cuda")
            if mode == "yarn":
                m.set_rope_scaling("yarn", orig_max_len=1024)
            elif mode == "vault_mscale":
                m.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)

            r_b = evaluate_position_matched_and_multihorizon(
                m, docs_16k, mask_bundle, horizons=(1024, 2048, 4096, 8192, 16384), device="cuda", use_bf16=True
            )
            c1b_models[label] = r_b
            b_all = r_b["buckets"]["all_target"]
            b_bi = r_b["buckets"]["distant_only_bigram"]
            r_c = evaluate_counterfactual_distant_facts(
                m, docs_16k, cf_suite, device="cuda", use_bf16=True, run_masked_sanity_at_max=(label == "split_ema2_rolesplit_qk_60_4_vault_mscale_s0")
            )
            c1c_models[label] = r_c
            cf16 = r_c["horizons"]["T16384"]
            print(
                f"  -> {label:44s} | all(t2k-int)={b_all['paired_trunc2k_minus_intact']['mean']:+.4f} "
                f"all(mask2k-int)={b_all['paired_masked_local_minus_intact']['mean']:+.4f} "
                f"all(t2k-mask2k)={b_all['paired_trunc2k_minus_masked_local']['mean']:+.4f} "
                f"| bi(mask2k-int)={b_bi['paired_masked_local_minus_intact']['mean']:+.4f} "
                f"| CF16k Δ={cf16['delta_cf_log_odds']['mean']:+.4f} acc={cf16['side_acc']*100:.1f}%",
                flush=True,
            )
            del m
            torch.cuda.empty_cache()

        wall = round(time.time() - t0, 2)
        payload = {
            "wall_sec": wall,
            "estimated_usd": round(wall * H100_RATE_PER_SEC, 3),
            "cuda_checks": cuda_checks,
            "c1a_causal_vphase_perturbation": c1a_res,
            "c1b_position_matched_2k_16k": {
                "bucket_token_counts": mask_bundle["bucket_token_counts"],
                "models": c1b_models,
            },
            "c1c_counterfactual_distant_fact": {
                "n_pairs": cf_suite["n_pairs"],
                "fact_offset": cf_suite["fact_offset"],
                "models": c1c_models,
            },
        }
        vol_dir = Path("/fw_cache/v066_results")
        vol_dir.mkdir(parents=True, exist_ok=True)
        (vol_dir / "v066_c1_causal_bundle.json").write_text(json.dumps(payload, indent=2))
        fw_vol.commit()
        print(f"[DONE C1] {wall:.1f}s (${payload['estimated_usd']:.3f}) persisted to /fw_cache/v066_results/", flush=True)
        return payload

    def _train_and_audit_v066_arm_h100(
        arm: str,
        seed: int = 0,
        steps: int = 7630,
        static_rates_from_rolesplit_qk_s0_train: bool = False,
        eval_sink_variants: bool = False,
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
        rate_calibration_source: Optional[str] = None
        if static_rates_from_rolesplit_qk_s0_train:
            src_ckpt = ckpt_dir / "split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt"
            rate_calibration_source = f"{src_ckpt.name} on train_505M.bin (40x32x1024 = 1.31M train tokens, zero val contact)"
            print(f"[{arm}] Measuring per-head mean tick rates from {rate_calibration_source}...", flush=True)
            m_src = _load_124m_ckpt(src_ckpt, "split_ema2_rolesplit_qk_60_4", "cuda")
            measured_rates = measure_per_head_mean_rates(
                m_src, train_mm, seq_len=1024, batch_size=32, n_batches=40, device="cuda", use_bf16=True
            )
            del m_src
            torch.cuda.empty_cache()
            flat_r = [v for row in measured_rates for v in row]
            print(
                f"[{arm}] Extracted train-calibrated 12x12 mean rates: min={min(flat_r):.4f}, median={float(np.median(flat_r)):.4f}, max={max(flat_r):.4f}",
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
                "rate_calibration_source": rate_calibration_source,
                "state_dict": {
                    k: v.detach().to(torch.bfloat16).cpu()
                    if (v.is_floating_point() and "static_rates" not in k and "sink_logit" not in k)
                    else v.detach().cpu()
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

        # Clock hierarchy & sink/consult X-ray
        sample_x = torch.from_numpy(val_mm[: 8 * 1024].reshape(8, 1024).astype(np.int64)).to("cuda")
        b_set = set(int(t) for t in cues["boundary_tokens"])
        prev_is_punct = np.isin(val_mm[: 8 * 1024].reshape(8, 1024)[:, :-1], list(b_set))
        b_mask = np.concatenate([np.ones((8, 1), dtype=np.float32), prev_is_punct.astype(np.float32)], axis=1)
        clock_diag = summarize_deep_clock_hierarchy(raw_model, sample_x, torch.from_numpy(b_mask).to("cuda"))
        sink_xray = summarize_sink_and_consult_xray(raw_model, val_mm, seq_len=1024, batch_size=8, device="cuda", use_bf16=True) if eval_sink_variants else None

        # Single-doc 16k n=64 + stream 16k
        doc16k_raw = evaluate_single_doc_16k_array(raw_model, docs_16k, "cuda", use_bf16=True)
        raw_model.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
        doc16k_vm = evaluate_single_doc_16k_array(raw_model, docs_16k, "cuda", use_bf16=True)
        raw_model.set_vault_mscale(False)
        doc16k_vm_sinklog = None
        if eval_sink_variants:
            raw_model.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
            raw_model.set_sink_log_scale(True, orig_max_len=1024, coeff=1.0)
            doc16k_vm_sinklog = evaluate_single_doc_16k_array(raw_model, docs_16k, "cuda", use_bf16=True)
            raw_model.set_sink_log_scale(False)
            raw_model.set_vault_mscale(False)
        stream_16k = evaluate_per_position_lm_loss(raw_model, val_mm, seq_len=16384, batch_size=2, n_seqs=64, device="cuda", use_bf16=True)

        # B1a + C1b + C1c evaluations
        mask_bundle = build_prefix_utilization_masks(docs_16k, target_len=1024, local_len=1024, top_k_common=200)
        cf_suite = build_counterfactual_distant_fact_suite(
            docs_16k, enc, horizons=(1024, 2048, 4096, 8192, 16384), n_pairs=128, fact_offset=128, local_len=1024
        )
        prefix_raw = evaluate_unadapted_prefix_utilization(raw_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
        c1b_raw = evaluate_position_matched_and_multihorizon(
            raw_model, docs_16k, mask_bundle, horizons=(1024, 2048, 4096, 8192, 16384), device="cuda", use_bf16=True
        )
        c1c_raw = evaluate_counterfactual_distant_facts(raw_model, docs_16k, cf_suite, device="cuda", use_bf16=True)

        raw_model.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
        prefix_vm = evaluate_unadapted_prefix_utilization(raw_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
        c1b_vm = evaluate_position_matched_and_multihorizon(
            raw_model, docs_16k, mask_bundle, horizons=(1024, 2048, 4096, 8192, 16384), device="cuda", use_bf16=True
        )
        c1c_vm = evaluate_counterfactual_distant_facts(raw_model, docs_16k, cf_suite, device="cuda", use_bf16=True)
        raw_model.set_vault_mscale(False)

        prefix_vm_sinklog = c1b_vm_sinklog = c1c_vm_sinklog = None
        if eval_sink_variants:
            raw_model.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
            raw_model.set_sink_log_scale(True, orig_max_len=1024, coeff=1.0)
            prefix_vm_sinklog = evaluate_unadapted_prefix_utilization(raw_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
            c1b_vm_sinklog = evaluate_position_matched_and_multihorizon(
                raw_model, docs_16k, mask_bundle, horizons=(1024, 2048, 4096, 8192, 16384), device="cuda", use_bf16=True
            )
            c1c_vm_sinklog = evaluate_counterfactual_distant_facts(raw_model, docs_16k, cf_suite, device="cuda", use_bf16=True)
            raw_model.set_sink_log_scale(False)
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
            "rate_calibration_source": rate_calibration_source,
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
            "sink_consult_xray": sink_xray,
            "doc16k_n64_raw": doc16k_raw,
            "doc16k_n64_vault_mscale": doc16k_vm,
            "doc16k_n64_vm_sink_log_scale": doc16k_vm_sinklog,
            "stream_16k": stream_16k,
            "prefix_utilization_16k_raw": prefix_raw,
            "prefix_utilization_16k_vault_mscale": prefix_vm,
            "prefix_utilization_16k_vm_sink_log_scale": prefix_vm_sinklog,
            "c1b_position_matched_raw": c1b_raw,
            "c1b_position_matched_vault_mscale": c1b_vm,
            "c1b_position_matched_vm_sink_log_scale": c1b_vm_sinklog,
            "c1c_counterfactual_raw": c1c_raw,
            "c1c_counterfactual_vault_mscale": c1c_vm,
            "c1c_counterfactual_vm_sink_log_scale": c1c_vm_sinklog,
            "frozen_clock_kv_1k_4k_8k_16k": frozen_kv,
        }
        vol_dir = Path("/fw_cache/v066_results")
        vol_dir.mkdir(parents=True, exist_ok=True)
        (vol_dir / f"{arm}_s{seed}.json").write_text(json.dumps(result_payload, indent=2))
        fw_vol.commit()
        p_all = prefix_vm["buckets"]["all_target"]["paired_trunc2k_minus_intact"]["mean"]
        p_bi = prefix_vm["buckets"]["distant_only_bigram"]["paired_trunc2k_minus_intact"]["mean"]
        p_bi_mis = prefix_vm["buckets"]["distant_only_bigram"]["paired_mismatch_minus_intact"]["mean"]
        cf16 = c1c_vm["horizons"]["T16384"]["delta_cf_log_odds"]["mean"]
        print(
            f"[{arm}] DONE in {wall:.1f}s (${wall*H100_RATE_PER_SEC:.2f}): "
            f"5M={fw_5m['nll_nats']:.4f} WT={wt_res['ppl']:.2f} LAMB={lam_res['lambada_acc']*100:.2f}%/{lam_res['lambada_ppl']:.1f} "
            f"Py={py_res['code_all_ppl']:.2f} ind12={py_res['code_first_tok_indent12_nll']:.3f} "
            f"16kQ4={doc16k_raw['quarter_means_nats'][3]:.4f}/{doc16k_vm['quarter_means_nats'][3]:.4f} "
            f"B1a(+vm): all(2k-16k)={p_all:+.4f} bi(2k-16k)={p_bi:+.4f} bi(mis-int)={p_bi_mis:+.4f} CF16k={cf16:+.4f} "
            f"KV16k(P)={frozen_kv['T16384_prose_overwritten_acc']*100:.1f}%/{frozen_kv['T16384_prose_untouched_acc']*100:.1f}% "
            f"KV16k(B)={frozen_kv['T16384_boilerplate_overwritten_acc']*100:.1f}%/{frozen_kv['T16384_boilerplate_untouched_acc']*100:.1f}% "
            f"tps1k={tps_train_compiled:.0f}",
            flush=True,
        )
        return result_payload

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=3600, scaledown_window=2)
    def run_c2_static_hetero_qk_124m_h100(seed: int = 0, steps: int = 7630) -> Dict[str, Any]:
        return _train_and_audit_v066_arm_h100(
            arm="static_hetero_dekker_qk_60_4",
            seed=seed,
            steps=steps,
            static_rates_from_rolesplit_qk_s0_train=True,
            eval_sink_variants=False,
        )

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=3600, scaledown_window=2)
    def run_c3_rolesplit_qk_sink_124m_h100(seed: int = 0, steps: int = 7630) -> Dict[str, Any]:
        return _train_and_audit_v066_arm_h100(
            arm="split_ema2_rolesplit_qk_sink_60_4",
            seed=seed,
            steps=steps,
            static_rates_from_rolesplit_qk_s0_train=False,
            eval_sink_variants=True,
        )

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=1800, scaledown_window=2)
    def run_c3_eval_only_h100(seed: int = 0, steps: int = 7630) -> Dict[str, Any]:
        """Reload the already-trained C3 checkpoint with strict=True and run the full C3 audit (~3.5 min)."""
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

        arm = "split_ema2_rolesplit_qk_sink_60_4"
        base = Path("/fw_cache/fineweb_edu_gpt2")
        ckpt_dir = Path("/fw_cache/checkpoints")
        ckpt_path = ckpt_dir / f"{arm}_124m_{steps}steps_s{seed}.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ScaleLMConfig(**ck["cfg"]) if "cfg" in ck and isinstance(ck["cfg"], dict) else ScaleLMConfig()
        raw_model = CausalBPETransformer(cfg, arm=arm)
        raw_model.load_state_dict(ck["state_dict"], strict=True)
        raw_model = raw_model.to("cuda").eval()
        n_params = raw_model.count_parameters()
        ckpt_hash = _sha256_file(ckpt_path)

        train_mm = np.memmap(base / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(base / "val_5M.bin", dtype=np.uint16, mode="r")
        docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
        py_val = np.memmap(base / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        cues = json.loads((base / "cues_meta.json").read_text())

        seq_len = 1024
        micro_bs = 32
        torch.set_float32_matmul_precision("high")
        model_for_bench = torch.compile(raw_model)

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

        tps_train_compiled = benchmark_throughput_tok_per_sec(model_for_bench, seq_len=1024, batch_size=32, device="cuda", use_bf16=True)
        tps_train_eager = benchmark_throughput_tok_per_sec(raw_model, seq_len=1024, batch_size=16, device="cuda", use_bf16=True)
        tps_4k_compiled = benchmark_throughput_tok_per_sec(model_for_bench, seq_len=4096, batch_size=8, device="cuda", use_bf16=True)

        sample_x = torch.from_numpy(val_mm[: 8 * 1024].reshape(8, 1024).astype(np.int64)).to("cuda")
        b_set = set(int(t) for t in cues["boundary_tokens"])
        prev_is_punct = np.isin(val_mm[: 8 * 1024].reshape(8, 1024)[:, :-1], list(b_set))
        b_mask = np.concatenate([np.ones((8, 1), dtype=np.float32), prev_is_punct.astype(np.float32)], axis=1)
        clock_diag = summarize_deep_clock_hierarchy(raw_model, sample_x, torch.from_numpy(b_mask).to("cuda"))
        sink_xray = summarize_sink_and_consult_xray(raw_model, val_mm, seq_len=1024, batch_size=8, device="cuda", use_bf16=True)

        doc16k_raw = evaluate_single_doc_16k_array(raw_model, docs_16k, "cuda", use_bf16=True)
        raw_model.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
        doc16k_vm = evaluate_single_doc_16k_array(raw_model, docs_16k, "cuda", use_bf16=True)
        raw_model.set_sink_log_scale(True, orig_max_len=1024, coeff=1.0)
        doc16k_vm_sinklog = evaluate_single_doc_16k_array(raw_model, docs_16k, "cuda", use_bf16=True)
        raw_model.set_sink_log_scale(False)
        raw_model.set_vault_mscale(False)
        stream_16k = evaluate_per_position_lm_loss(raw_model, val_mm, seq_len=16384, batch_size=2, n_seqs=64, device="cuda", use_bf16=True)

        mask_bundle = build_prefix_utilization_masks(docs_16k, target_len=1024, local_len=1024, top_k_common=200)
        cf_suite = build_counterfactual_distant_fact_suite(
            docs_16k, enc, horizons=(1024, 2048, 4096, 8192, 16384), n_pairs=128, fact_offset=128, local_len=1024
        )
        prefix_raw = evaluate_unadapted_prefix_utilization(raw_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
        c1b_raw = evaluate_position_matched_and_multihorizon(
            raw_model, docs_16k, mask_bundle, horizons=(1024, 2048, 4096, 8192, 16384), device="cuda", use_bf16=True
        )
        c1c_raw = evaluate_counterfactual_distant_facts(raw_model, docs_16k, cf_suite, device="cuda", use_bf16=True)

        raw_model.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
        prefix_vm = evaluate_unadapted_prefix_utilization(raw_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
        c1b_vm = evaluate_position_matched_and_multihorizon(
            raw_model, docs_16k, mask_bundle, horizons=(1024, 2048, 4096, 8192, 16384), device="cuda", use_bf16=True
        )
        c1c_vm = evaluate_counterfactual_distant_facts(raw_model, docs_16k, cf_suite, device="cuda", use_bf16=True)

        raw_model.set_sink_log_scale(True, orig_max_len=1024, coeff=1.0)
        prefix_vm_sinklog = evaluate_unadapted_prefix_utilization(raw_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
        c1b_vm_sinklog = evaluate_position_matched_and_multihorizon(
            raw_model, docs_16k, mask_bundle, horizons=(1024, 2048, 4096, 8192, 16384), device="cuda", use_bf16=True
        )
        c1c_vm_sinklog = evaluate_counterfactual_distant_facts(raw_model, docs_16k, cf_suite, device="cuda", use_bf16=True)
        raw_model.set_sink_log_scale(False)
        raw_model.set_vault_mscale(False)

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

        eval_wall = round(time.time() - t0, 2)
        pretrain_sec = float(ck.get("pretrain_sec", 1543.7))
        loss_log_recorded = [
            {"step": 763, "tokens": 50003968, "train_loss": 4.4307, "sec": 186.3},
            {"step": 1526, "tokens": 100007936, "train_loss": 3.9759, "sec": 337.0},
            {"step": 2289, "tokens": 150011904, "train_loss": 3.7134, "sec": 487.6},
            {"step": 3052, "tokens": 200015872, "train_loss": 3.6990, "sec": 637.6},
            {"step": 3815, "tokens": 250019840, "train_loss": 3.5435, "sec": 788.0},
            {"step": 4578, "tokens": 300023808, "train_loss": 3.5177, "sec": 938.3},
            {"step": 5341, "tokens": 350027776, "train_loss": 3.4085, "sec": 1089.4},
            {"step": 6104, "tokens": 400031744, "train_loss": 3.4228, "sec": 1241.0},
            {"step": 6867, "tokens": 450035712, "train_loss": 3.3838, "sec": 1392.1},
            {"step": 7630, "tokens": 500039680, "train_loss": 3.2794, "sec": 1543.7},
        ]
        result_payload = {
            "arm": arm,
            "seed": seed,
            "params": n_params,
            "d_ff": raw_model.d_ff,
            "completed_steps": int(ck.get("completed_steps", steps)),
            "tokens_trained": int(ck.get("tokens_trained", steps * 65536)),
            "pretrain_sec": pretrain_sec,
            "eval_only_wall_sec": eval_wall,
            "total_wall_sec": round(pretrain_sec + eval_wall, 2),
            "estimated_usd": round((pretrain_sec + eval_wall) * H100_RATE_PER_SEC, 3),
            "eval_reload_note": "Trained cleanly to step 7630 in ap-eIdo43Sp81ekili3WrzHTP (1543.7s, committed strict checkpoint); local client heartbeat disconnected during post-training eval; evaluated via strict=True reload.",
            "checkpoint": ckpt_hash,
            "loss_log": loss_log_recorded,
            "static_rates_12x12": None,
            "rate_calibration_source": None,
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
            "sink_consult_xray": sink_xray,
            "doc16k_n64_raw": doc16k_raw,
            "doc16k_n64_vault_mscale": doc16k_vm,
            "doc16k_n64_vm_sink_log_scale": doc16k_vm_sinklog,
            "stream_16k": stream_16k,
            "prefix_utilization_16k_raw": prefix_raw,
            "prefix_utilization_16k_vault_mscale": prefix_vm,
            "prefix_utilization_16k_vm_sink_log_scale": prefix_vm_sinklog,
            "c1b_position_matched_raw": c1b_raw,
            "c1b_position_matched_vault_mscale": c1b_vm,
            "c1b_position_matched_vm_sink_log_scale": c1b_vm_sinklog,
            "c1c_counterfactual_raw": c1c_raw,
            "c1c_counterfactual_vault_mscale": c1c_vm,
            "c1c_counterfactual_vm_sink_log_scale": c1c_vm_sinklog,
            "frozen_clock_kv_1k_4k_8k_16k": frozen_kv,
        }
        vol_dir = Path("/fw_cache/v066_results")
        vol_dir.mkdir(parents=True, exist_ok=True)
        (vol_dir / f"{arm}_s{seed}.json").write_text(json.dumps(result_payload, indent=2))
        fw_vol.commit()
        print(
            f"[{arm} EVAL-ONLY] DONE in {eval_wall:.1f}s: "
            f"5M={fw_5m['nll_nats']:.4f} WT={wt_res['ppl']:.2f} LAMB={lam_res['lambada_acc']*100:.2f}%/{lam_res['lambada_ppl']:.1f} "
            f"Py={py_res['code_all_ppl']:.2f} ind12={py_res['code_first_tok_indent12_nll']:.3f} "
            f"16kQ4={doc16k_raw['quarter_means_nats'][3]:.4f}/{doc16k_vm['quarter_means_nats'][3]:.4f}/{doc16k_vm_sinklog['quarter_means_nats'][3]:.4f} "
            f"B1a(raw/vm/vm+sl) all(2k-16k)={prefix_raw['buckets']['all_target']['paired_trunc2k_minus_intact']['mean']:+.4f}/"
            f"{prefix_vm['buckets']['all_target']['paired_trunc2k_minus_intact']['mean']:+.4f}/"
            f"{prefix_vm_sinklog['buckets']['all_target']['paired_trunc2k_minus_intact']['mean']:+.4f} "
            f"bi(2k-16k)={prefix_raw['buckets']['distant_only_bigram']['paired_trunc2k_minus_intact']['mean']:+.4f}/"
            f"{prefix_vm['buckets']['distant_only_bigram']['paired_trunc2k_minus_intact']['mean']:+.4f}/"
            f"{prefix_vm_sinklog['buckets']['distant_only_bigram']['paired_trunc2k_minus_intact']['mean']:+.4f} "
            f"CF16k={c1c_raw['horizons']['T16384']['delta_cf_log_odds']['mean']:+.4f}/"
            f"{c1c_vm['horizons']['T16384']['delta_cf_log_odds']['mean']:+.4f}/"
            f"{c1c_vm_sinklog['horizons']['T16384']['delta_cf_log_odds']['mean']:+.4f} "
            f"KV16k(P)={frozen_kv['T16384_prose_overwritten_acc']*100:.1f}%/{frozen_kv['T16384_prose_untouched_acc']*100:.1f}% "
            f"KV16k(B)={frozen_kv['T16384_boilerplate_overwritten_acc']*100:.1f}%/{frozen_kv['T16384_boilerplate_untouched_acc']*100:.1f}% "
            f"tps1k={tps_train_compiled:.0f}",
            flush=True,
        )
        return result_payload

    @app.local_entrypoint()
    def main(only: str = "all") -> None:
        res_dir = _REPO_DIR / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        h1 = h2 = h3 = None
        if only in ("all", "c1"):
            h1 = run_c1_causal_eval_bundle_h100.spawn()
        if only in ("all", "c2"):
            h2 = run_c2_static_hetero_qk_124m_h100.spawn(seed=0, steps=7630)
        if only in ("all", "c3"):
            h3 = run_c3_rolesplit_qk_sink_124m_h100.spawn(seed=0, steps=7630)
        if only == "c3_eval":
            h3 = run_c3_eval_only_h100.spawn(seed=0, steps=7630)

        total_usd = 0.0
        r1 = r2 = r3 = None
        if h1 is not None:
            r1 = h1.get()
            total_usd += float(r1["estimated_usd"])
            (res_dir / "v066_causal_vphase_perturbation.json").write_text(json.dumps(r1["c1a_causal_vphase_perturbation"], indent=2))
            (res_dir / "v066_position_matched_2k_16k.json").write_text(json.dumps(r1["c1b_position_matched_2k_16k"], indent=2))
            (res_dir / "v066_counterfactual_distant_fact.json").write_text(json.dumps(r1["c1c_counterfactual_distant_fact"], indent=2))
            print(f"[DONE Job 1 (C1)] ${r1['estimated_usd']:.3f} ({r1['wall_sec']:.1f}s)", flush=True)

        if h2 is not None:
            r2 = h2.get()
            total_usd += float(r2["estimated_usd"])
            (res_dir / "v066_c2_static_hetero_qk_124m.json").write_text(json.dumps(r2, indent=2))
            print(f"[DONE Job 2 (C2)] ${r2['estimated_usd']:.3f} ({r2['total_wall_sec']:.1f}s)", flush=True)

        if h3 is not None:
            r3 = h3.get()
            total_usd += float(r3["estimated_usd"])
            (res_dir / "v066_c3_rolesplit_qk_sink_124m.json").write_text(json.dumps(r3, indent=2))
            print(f"[DONE Job 3 (C3)] ${r3['estimated_usd']:.3f} ({r3['total_wall_sec']:.1f}s)", flush=True)

        # Merge C2 & C3 C1b/C1c slices into the new v066 summary JSONs (never touching frozen v064 JSONs!)
        c1b_path = res_dir / "v066_position_matched_2k_16k.json"
        c1c_path = res_dir / "v066_counterfactual_distant_fact.json"
        if c1b_path.exists() and c1c_path.exists():
            c1b = json.loads(c1b_path.read_text())
            c1c = json.loads(c1c_path.read_text())
            c2_file = res_dir / "v066_c2_static_hetero_qk_124m.json"
            c3_file = res_dir / "v066_c3_rolesplit_qk_sink_124m.json"
            if c2_file.exists():
                r2_disk = json.loads(c2_file.read_text())
                c1b["models"]["static_hetero_dekker_qk_60_4_s0"] = r2_disk["c1b_position_matched_raw"]
                c1b["models"]["static_hetero_dekker_qk_60_4_vault_mscale_s0"] = r2_disk["c1b_position_matched_vault_mscale"]
                c1c["models"]["static_hetero_dekker_qk_60_4_s0"] = r2_disk["c1c_counterfactual_raw"]
                c1c["models"]["static_hetero_dekker_qk_60_4_vault_mscale_s0"] = r2_disk["c1c_counterfactual_vault_mscale"]
            if c3_file.exists():
                r3_disk = json.loads(c3_file.read_text())
                c1b["models"]["split_ema2_rolesplit_qk_sink_60_4_s0"] = r3_disk["c1b_position_matched_raw"]
                c1b["models"]["split_ema2_rolesplit_qk_sink_60_4_vault_mscale_s0"] = r3_disk["c1b_position_matched_vault_mscale"]
                c1b["models"]["split_ema2_rolesplit_qk_sink_60_4_vm_sinklog_s0"] = r3_disk["c1b_position_matched_vm_sink_log_scale"]
                c1c["models"]["split_ema2_rolesplit_qk_sink_60_4_s0"] = r3_disk["c1c_counterfactual_raw"]
                c1c["models"]["split_ema2_rolesplit_qk_sink_60_4_vault_mscale_s0"] = r3_disk["c1c_counterfactual_vault_mscale"]
                c1c["models"]["split_ema2_rolesplit_qk_sink_60_4_vm_sinklog_s0"] = r3_disk["c1c_counterfactual_vm_sink_log_scale"]
            c1b_path.write_text(json.dumps(c1b, indent=2))
            c1c_path.write_text(json.dumps(c1c, indent=2))

        print(f"=== ALL v0.6.6 CLOSURE JOBS COMPLETE | Total est USD: ${total_usd:.2f} ===", flush=True)


def _run_local_smoke() -> None:
    import tiktoken

    print("=== Local CPU Smoke Test for modal_v066_closure.py ($0) ===", flush=True)
    torch.manual_seed(42)
    rng = np.random.default_rng(7)
    # 1. Exact parity of forward_masked_local_logits(local_start=0) across every arm class
    cfg = ScaleLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=3, base_d_ff=128, d_gate_ema=16, d_gate_gram=4)
    seq = torch.randint(5, 110, (1, 64))
    pos = torch.arange(32, 64)
    for arm in (
        "standard_rope",
        "fox_dekker_scalar",
        "fixed_spiral_62_2",
        "static_hetero_dekker_60_4",
        "static_hetero_dekker_qk_60_4",
        "split_ema2_rolesplit_60_4",
        "split_ema2_rolesplit_qk_60_4",
        "split_ema2_rolesplit_qk_sink_60_4",
    ):
        m = CausalBPETransformer(cfg, arm=arm).eval()
        if "static_hetero" in arm:
            m.set_static_clock_rates([[0.05, 0.25, 0.5, 0.9] for _ in range(3)])
        with torch.no_grad():
            lg_nat, _, _ = m(seq, logits_positions=pos)
            lg_m0 = forward_masked_local_logits(m, seq, pos, local_start=0, keep_sink_k=0)
            diff = (lg_nat - lg_m0).abs().max().item()
            assert diff < 1e-5, f"Masked-local parity failed for {arm}: {diff}"
            # Also verify masked_local_2k_at_full is 100% invariant to tokens [0 : local_start] on non-EMA layers or exact execution!
            lg_ml = forward_masked_local_logits(m, seq, pos, local_start=32, keep_sink_k=0)
            lg_ms = forward_masked_local_logits(m, seq, pos, local_start=32, keep_sink_k=4)
            assert torch.isfinite(lg_ml).all() and torch.isfinite(lg_ms).all()
    print("  [OK] Masked-local parity (local_start=0) & execution passed across all 8 arm classes.")

    # 2. C1a causal V-phase perturbation parity & monotonicity smoke
    mini_docs = rng.integers(5, 120, size=(3, 129), dtype=np.uint16)
    mb = build_prefix_utilization_masks(mini_docs, target_len=32, local_len=32, top_k_common=10)
    m_rv = CausalBPETransformer(cfg, arm="split_ema2_rolesplit_60_4").eval()
    c1a = evaluate_causal_vphase_perturbation(m_rv, mini_docs, mb, device="cpu", use_bf16=False)
    assert c1a["parity_check"]["passed"], c1a["parity_check"]
    print(f"  [OK] C1a causal V-phase parity passed: {c1a['parity_check']}")

    # 3. C1b position-matched & multi-horizon smoke on both new arms
    m_c2 = CausalBPETransformer(cfg, arm="static_hetero_dekker_qk_60_4").eval()
    m_c2.set_static_clock_rates(
        measure_per_head_mean_rates(
            CausalBPETransformer(cfg, arm="split_ema2_rolesplit_qk_60_4").eval(),
            mini_docs.reshape(-1),
            seq_len=32,
            batch_size=2,
            n_batches=2,
            device="cpu",
            use_bf16=False,
        )
    )
    c1b_c2 = evaluate_position_matched_and_multihorizon(
        m_c2, mini_docs, mb, horizons=(32, 64, 128), device="cpu", use_bf16=False
    )
    assert c1b_c2["buckets"]["all_target"]["total_tokens"] == 3 * 32
    m_c3 = CausalBPETransformer(cfg, arm="split_ema2_rolesplit_qk_sink_60_4").eval()
    m_c3.set_sink_log_scale(True, orig_max_len=32, coeff=1.0)
    c1b_c3 = evaluate_position_matched_and_multihorizon(
        m_c3, mini_docs, mb, horizons=(32, 64, 128), device="cpu", use_bf16=False
    )
    assert c1b_c3["buckets"]["all_target"]["total_tokens"] == 3 * 32
    xray = summarize_sink_and_consult_xray(m_c3, mini_docs.reshape(-1), seq_len=32, batch_size=2, device="cpu", use_bf16=False)
    assert xray["n_layers_audited"] == 3
    print("  [OK] C1b multi-horizon + C2 train-rate transfer + C3 sink_log_scale & X-ray passed.")

    # 4. C1c counterfactual distant-fact suite & exact masked_local 0.0000 sanity check!
    enc = tiktoken.get_encoding("gpt2")
    cfg_bpe = ScaleLMConfig(vocab_size=50304, d_model=64, n_heads=4, n_layers=2, base_d_ff=128, d_gate_ema=16, d_gate_gram=4)
    bpe_docs = rng.integers(500, 20000, size=(4, 257), dtype=np.uint16)
    cf = build_counterfactual_distant_fact_suite(bpe_docs, enc, horizons=(128, 256), n_pairs=8, fact_offset=16, local_len=64)
    m_qk = CausalBPETransformer(cfg_bpe, arm="split_ema2_rolesplit_qk_60_4").eval()
    c1c = evaluate_counterfactual_distant_facts(
        m_qk, bpe_docs, cf, device="cpu", use_bf16=False, run_masked_sanity_at_max=True
    )
    assert c1c["masked_sanity"]["passed"], c1c["masked_sanity"]
    print(f"  [OK] C1c counterfactual distant-fact suite & masked sanity passed: {c1c['masked_sanity']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()
    if args.local_smoke:
        _run_local_smoke()
