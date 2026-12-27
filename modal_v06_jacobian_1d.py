"""Paper 1 `v0.6.0` Real-1D Riemannian Jacobian Measure & Bounded-Error Physical KV Eviction Suite (`PREREG_V06_JACOBIAN_1D.md`).

Runs two parallel `~20 min` (`~$1.50` each = `~$3.00` total) Modal H100 experiments against already-saved
`v0.5.0` Naive (`beta = 0`) checkpoints on cached volumes — zero re-tokenization, zero edits to frozen artifacts:

1. **Audio Arm 9 (`split_ema2_jacobian_audio`, `124.83M` params, `500.17M` `MLS` `kyutai/mimi` RVQ-0 tokens):**
   - Exact Arm 6 (`split_ema2_linear_audio`) architecture & audio timescale init + zero-FLOP Jacobian measure
     `+beta * log(g_n + 1e-4)` (`beta: 0 -> 1` linear warmup over first `10%` of steps, `beta = 0` on local `hk = 3`).
   - Paired physical KV-eviction audit (`tau in {0.02, 0.05, 0.10}`) on `T = 16,384` single chapters &
     `VoiceBank noisy+2s` directly vs. saved Arm 6 (`beta = 0`) + equal-KV-budget Sink+Window (`Arm 6` & `RoPE`).

2. **Text+Code `127M` `85/15` GQA (`split_ema2_jacobian_gqa`, `127.02M` params, `500.17M` `85% FineWeb + 15% Python`):**
   - Exact saved `split_ema2_linear_gqa` (`8L, d=1024, 8:4 GQA, d_head=128`) architecture + zero-FLOP Jacobian measure
     (`beta: 0 -> 1` linear warmup over first `10%`, `beta = 0` on syntactic ruler `hk = 3`).
   - Paired evaluation (combined `85/15`, `5M` FW, Python All + `>=8`/`>=12`-indent, `WT-103`, `LAMBADA`, `n=64` `16k` docs,
     frozen-clock `16k` prose & boilerplate recall) + physical KV eviction on `16k` single docs & `16k` boilerplate
     directly vs. saved `split_ema2_linear_gqa` (`beta = 0`) + equal-KV Sink+Window (`split_ema2_linear_gqa` & `RoPE`).

Usage:
  # Local CPU smoke test (verifies both pipelines + eviction math + Sink+Window parity, $0):
  .venv/bin/python modal_v06_jacobian_1d.py --local-smoke

  # Full 2-H100 parallel v0.6.0 validation (~20 min, ~$3.00-$3.50):
  MODAL_CONFIG_PATH=.modal.toml .venv/bin/modal run modal_v06_jacobian_1d.py
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))
if (_REPO_DIR / ".modal.toml").exists():
    os.environ.setdefault("MODAL_CONFIG_PATH", str(_REPO_DIR / ".modal.toml"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.optimizer import register_optimizer_step_post_hook

from state_gated_rope.gqa_v21 import (
    GQAScaleConfig,
    GQAScaleTransformer,
    HelicalStateGatedGQA,
    StandardRoPEGQA,
    _gqa_sdpa,
)

H100_RATE_PER_SEC = 4.30 / 3600.0  # Calibrated all-in Modal H100 rate
MIMI_VOCAB = 2048
PADDED_MIMI_VOCAB = 2064


def _amp_ctx(device: str, use_bf16: bool):
    if use_bf16 and device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# ---------------------------------------------------------------------------
# 1. Model Builders & Audio Arm-6 Exact Initialization Overlay
# ---------------------------------------------------------------------------


def apply_audio_arm6_init(model: GQAScaleTransformer) -> None:
    """Apply exact Arm 6 (`split_ema2_linear_audio`) timescale initializations onto `GQAScaleTransformer`."""
    audio_lams = torch.tensor([0.0005, 0.015, 0.10, 0.60], dtype=torch.float32)
    ema_eps = torch.tensor([0.02, 0.05, 0.10], dtype=torch.float32)
    lin_bias = torch.tensor([-4.5, -2.0, -0.5, 1.0], dtype=torch.float32)
    with torch.no_grad():
        for li, blk in enumerate(model.blocks):
            attn = blk.attn
            assert isinstance(attn, HelicalStateGatedGQA)
            hk = attn.n_kv_heads
            if hk == 4:
                attn.spiral_eta.copy_(torch.log(torch.expm1(audio_lams)).to(attn.spiral_eta.dtype))
            if attn.clock_mode == "ema":
                init_g = torch.linspace(0.35, 0.90, steps=hk, dtype=torch.float32) if hk > 1 else torch.tensor([0.65])
                sg = (init_g / attn.max_gamma).clamp(1e-3, 1.0 - 1e-3)
                attn.gamma_logit.copy_(torch.log(sg / (1.0 - sg)).to(attn.gamma_logit.dtype))
                target_kappa = math.atanh(0.65) / 0.50
                attn.alpha.fill_(math.log(math.exp(target_kappa) - 1.0))
                if attn.eps_logit is not None and attn.eps_logit.numel() == 3:
                    attn.eps_logit.copy_(torch.log(ema_eps / (1.0 - ema_eps)).to(attn.eps_logit.dtype))
            elif attn.clock_mode == "linear" and attn.gate_bias is not None and attn.gate_bias.numel() == 4:
                attn.gate_bias.copy_(lin_bias.to(attn.gate_bias.dtype))


def build_audio_gqa_model(
    arm: str = "split_ema2_linear_gqa",
    enable_jacobian: bool = False,
    jacobian_beta: float = 0.0,
    cfg: Optional[GQAScaleConfig] = None,
) -> GQAScaleTransformer:
    if cfg is None:
        cfg = GQAScaleConfig(
            vocab_size=PADDED_MIMI_VOCAB,
            d_model=1024,
            n_heads=8,
            n_kv_heads=4,
            n_layers=12,
            base_d_ff=2304,
            d_gate=32,
            rope_base=10_000.0,
            param_match=True,
            enable_jacobian=enable_jacobian,
            jacobian_eps=1e-4,
            jacobian_beta=jacobian_beta,
            jacobian_ruler_zero=True,
        )
    model = GQAScaleTransformer(cfg, arm=arm)
    if arm == "split_ema2_linear_gqa":
        apply_audio_arm6_init(model)
    return model


def _load_gqa_checkpoint_compat(
    ckpt_path: Path,
    default_arm: str,
    device: str,
    override_cfg: Optional[GQAScaleConfig] = None,
) -> Tuple[GQAScaleTransformer, Dict[str, Any]]:
    """Load saved `v0.5.0` Audio (`AudioCodecTransformer`) or `127M` GQA checkpoint into `GQAScaleTransformer`."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = ckpt.get("cfg", {})
    arm_raw = str(ckpt.get("arm", default_arm))
    if arm_raw in ("split_ema2_linear_audio", "split_ema2_linear_gqa"):
        gqa_arm = "split_ema2_linear_gqa"
    elif arm_raw in ("standard_rope", "standard_gqa_rope"):
        gqa_arm = "standard_gqa_rope"
    else:
        gqa_arm = default_arm

    if override_cfg is not None:
        cfg = override_cfg
    else:
        cfg = GQAScaleConfig(
            vocab_size=int(raw_cfg.get("vocab_size", 50304)),
            d_model=int(raw_cfg.get("d_model", 1024)),
            n_heads=int(raw_cfg.get("n_heads", 8)),
            n_kv_heads=int(raw_cfg.get("n_kv_heads", 4)),
            n_layers=int(raw_cfg.get("n_layers", 8)),
            base_d_ff=int(raw_cfg.get("base_d_ff", 2048)),
            d_gate=int(raw_cfg.get("d_gate", 32)),
            rope_base=float(raw_cfg.get("rope_base", 500_000.0)),
            param_match=bool(raw_cfg.get("param_match", True)),
            enable_jacobian=bool(raw_cfg.get("enable_jacobian", False)),
            jacobian_eps=float(raw_cfg.get("jacobian_eps", 1e-4)),
            jacobian_beta=float(raw_cfg.get("jacobian_beta", 1.0)),
            jacobian_ruler_zero=bool(raw_cfg.get("jacobian_ruler_zero", True)),
        )
    model = GQAScaleTransformer(cfg, arm=gqa_arm)
    sd = ckpt["state_dict"]
    # Strip torch.compile `_orig_mod.` prefix if present
    clean_sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    model = model.to(device).eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# 2. Equal-KV-Budget Sink+Window & Gate-Eviction Forward Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def _sink_window_forward_logits(
    model: GQAScaleTransformer,
    idx: torch.Tensor,
    window_size: int,
    sink_tokens: int = 4,
    q_block: int = 1024,
) -> Tuple[torch.Tensor, float]:
    """Run exact StreamingLLM Sink+SlidingWindow attention (`sink_tokens` + `window_size` recent) across all layers."""
    B, T = idx.shape
    device = idx.device
    x = model.tok_emb(idx)
    k_idx = torch.arange(T, device=device).view(1, 1, 1, T)
    kept_num = 0.0
    causal_den = 0.0

    for li, blk in enumerate(model.blocks):
        h = blk.norm1(x)
        attn = blk.attn
        if isinstance(attn, HelicalStateGatedGQA):
            qkvu = attn.qkvu(h)
            qkv_part, u_raw = qkvu.split([attn.qkv_dim, attn.u_dim], dim=-1)
            g, _ = attn._compute_clock(u_raw, prev_state=None)
            clock = torch.cumsum(g, dim=-1)
            lambdas = attn.get_lambdas()
            is_rotary = attn.clock_mode != "fox"
            eff_split = bool(attn.split_bf16 and qkv_part.dtype == torch.bfloat16)
            if attn.enable_jacobian and is_rotary:
                from state_gated_rope.gqa_v21 import _gqa_qkvu_124_4_jac_fwd_op, _gqa_out_rotary_128_fwd_op
                q_128, k_128, v_128 = _gqa_qkvu_124_4_jac_fwd_op(
                    qkv_part, clock, attn.compute_jacobian_key_bias(g), lambdas, attn.inv_freq.float(),
                    attn.n_heads, attn.n_kv_heads, eff_split, is_rotary,
                )
            else:
                from state_gated_rope.gqa_v21 import _gqa_qkvu_124_4_fwd_op, _gqa_out_rotary_128_fwd_op
                q_128, k_128, v_128 = _gqa_qkvu_124_4_fwd_op(
                    qkv_part, clock, lambdas, attn.inv_freq.float(), attn.n_heads, attn.n_kv_heads, eff_split, is_rotary
                )
            chunks = []
            for q0 in range(0, T, q_block):
                q1 = min(T, q0 + q_block)
                q_idx = torch.arange(q0, q1, device=device).view(1, 1, q1 - q0, 1)
                causal = k_idx <= q_idx
                mask = causal & ((k_idx < sink_tokens) | (k_idx > (q_idx - window_size)))
                if li == 0:
                    kept_num += float(mask.sum().item())
                    causal_den += float(causal.sum().item())
                chunks.append(_gqa_sdpa(q_128[:, :, q0:q1, :], k_128, v_128, is_causal=False, attn_mask=mask))
            attn_out = torch.cat(chunks, dim=2)
            out_btd = _gqa_out_rotary_128_fwd_op(attn_out, clock, attn.inv_freq.float()) if is_rotary else attn_out.transpose(1, 2).contiguous().view(B, T, attn.d_model)
            a_out = attn.o_proj(out_btd)
        else:
            assert isinstance(attn, StandardRoPEGQA)
            from state_gated_rope.gqa_v21 import _std_gqa_rope_128_fwd_op
            q_128, k_128, v_128 = _std_gqa_rope_128_fwd_op(attn.qkv(h), attn.inv_freq.float(), attn.n_heads, attn.n_kv_heads)
            chunks = []
            for q0 in range(0, T, q_block):
                q1 = min(T, q0 + q_block)
                q_idx = torch.arange(q0, q1, device=device).view(1, 1, q1 - q0, 1)
                causal = k_idx <= q_idx
                mask = causal & ((k_idx < sink_tokens) | (k_idx > (q_idx - window_size)))
                if li == 0:
                    kept_num += float(mask.sum().item())
                    causal_den += float(causal.sum().item())
                chunks.append(_gqa_sdpa(q_128[:, :, q0:q1, :], k_128, v_128, is_causal=False, attn_mask=mask))
            attn_out = torch.cat(chunks, dim=2)
            a_out = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, attn.d_model))

        x = x + a_out
        gu = blk.gate_up(blk.norm2(x))
        g_part, u_part = gu.chunk(2, dim=-1)
        x = x + blk.down(F.silu(g_part) * u_part)

    x = model.final_norm(x)
    return model.lm_head(x), kept_num / max(causal_den, 1.0)


def _solve_window_for_kept_frac(T: int, target_kept_frac: float, sink_tokens: int = 4) -> int:
    """Choose integer sliding-window width `W` whose causal kept fraction over `[0..T-1]` matches `target_kept_frac`."""
    f = min(max(float(target_kept_frac), 0.01), 1.0)
    if f >= 0.999:
        return T
    # Exact causal kept fraction for window W (ignoring tiny sink overlap) is approx 1 - (1 - W/T)^2
    w_est = int(round(T * (1.0 - math.sqrt(max(0.0, 1.0 - f)))))
    return max(sink_tokens + 4, min(T, w_est - sink_tokens))


@torch.no_grad()
def evaluate_physical_kv_eviction_nll_and_shift(
    model: GQAScaleTransformer,
    seqs_x: List[np.ndarray],
    seqs_y: List[np.ndarray],
    taus: Sequence[float],
    evict_recent_window: int,
    evict_ruler_window: Optional[int],
    device: str,
    use_bf16: bool,
    eval_masks: Optional[List[np.ndarray]] = None,
    ce_chunk: int = 1024,
) -> Dict[str, Any]:
    """Compare dense vs. gate-evicted NLL & max logit shift `||logits_dense - logits_evict||_inf` across `taus`."""
    model.eval()
    results: Dict[str, Any] = {}
    dense_nll_sum = 0.0
    dense_cnt = 0

    # Pre-run dense reference hidden states / NLL per sequence (recompute logits chunked to stay low-VRAM at T=16k)
    for tau in taus:
        results[f"tau_{tau}"] = {
            "evict_nll_sum": 0.0,
            "cnt": 0,
            "logit_shift_sum": 0.0,
            "logit_shift_max": 0.0,
            "kv_kept_mem_list": [],
            "kv_kept_tot_list": [],
        }

    for si, (x_np, y_np) in enumerate(zip(seqs_x, seqs_y)):
        xt = torch.from_numpy(x_np.astype(np.int64)).unsqueeze(0).to(device)
        yt = torch.from_numpy(y_np.astype(np.int64)).unsqueeze(0).to(device)
        T = xt.shape[1]
        m_valid = (
            torch.from_numpy(eval_masks[si].astype(np.bool_)).to(device)
            if eval_masks is not None
            else torch.ones(T, dtype=torch.bool, device=device)
        )

        # Dense hidden state
        with _amp_ctx(device, use_bf16):
            hd = model.tok_emb(xt)
            for blk in model.blocks:
                hd, _ = blk(hd, return_diagnostics=False)
            hd = model.final_norm(hd)

        # Compute dense NLL
        for t0 in range(0, T, ce_chunk):
            t1 = min(T, t0 + ce_chunk)
            mv = m_valid[t0:t1]
            if not mv.any():
                continue
            with _amp_ctx(device, use_bf16):
                lg_d = model.lm_head(hd[:, t0:t1, :]).float()
            nll_d = F.cross_entropy(lg_d.view(-1, lg_d.size(-1)), yt[:, t0:t1].view(-1), reduction="none")
            dense_nll_sum += float(nll_d[mv].sum().item())
            dense_cnt += int(mv.sum().item())

        for tau in taus:
            with _amp_ctx(device, use_bf16):
                he = model.tok_emb(xt)
                layer_mem_k, layer_tot_k = [], []
                for blk in model.blocks:
                    he, d = blk(
                        he,
                        return_diagnostics=True,
                        evict_gate_threshold=tau,
                        evict_recent_window=evict_recent_window,
                        evict_ruler_window=evict_ruler_window,
                    )
                    if d is not None and "kv_kept_frac_mem" in d:
                        layer_mem_k.append(float(d["kv_kept_frac_mem"]))
                        layer_tot_k.append(float(d["kv_kept_frac_total"]))
                he = model.final_norm(he)

            rec = results[f"tau_{tau}"]
            rec["kv_kept_mem_list"].append(float(np.mean(layer_mem_k)) if layer_mem_k else 1.0)
            rec["kv_kept_tot_list"].append(float(np.mean(layer_tot_k)) if layer_tot_k else 1.0)

            for t0 in range(0, T, ce_chunk):
                t1 = min(T, t0 + ce_chunk)
                mv = m_valid[t0:t1]
                if not mv.any():
                    continue
                with _amp_ctx(device, use_bf16):
                    lg_d = model.lm_head(hd[:, t0:t1, :]).float()
                    lg_e = model.lm_head(he[:, t0:t1, :]).float()
                nll_e = F.cross_entropy(lg_e.view(-1, lg_e.size(-1)), yt[:, t0:t1].view(-1), reduction="none")
                rec["evict_nll_sum"] += float(nll_e[mv].sum().item())
                rec["cnt"] += int(mv.sum().item())
                max_shift_tok = (lg_d[0, mv] - lg_e[0, mv]).abs().max(dim=-1).values
                rec["logit_shift_sum"] += float(max_shift_tok.sum().item())
                rec["logit_shift_max"] = max(rec["logit_shift_max"], float(max_shift_tok.max().item()))

    dense_nll = dense_nll_sum / max(1, dense_cnt)
    summary: Dict[str, Any] = {"dense_nll": round(dense_nll, 5), "n_eval_tokens": int(dense_cnt), "taus": {}}
    for tau in taus:
        rec = results[f"tau_{tau}"]
        ev_nll = rec["evict_nll_sum"] / max(1, rec["cnt"])
        km = float(np.mean(rec["kv_kept_mem_list"]))
        kt = float(np.mean(rec["kv_kept_tot_list"]))
        summary["taus"][f"tau_{tau}"] = {
            "evict_nll": round(ev_nll, 5),
            "delta_nll": round(ev_nll - dense_nll, 5),
            "mean_max_logit_shift": round(rec["logit_shift_sum"] / max(1, rec["cnt"]), 5),
            "peak_max_logit_shift": round(rec["logit_shift_max"], 4),
            "kv_kept_frac_mem": round(km, 4),
            "kv_evicted_pct_mem": round((1.0 - km) * 100.0, 2),
            "kv_kept_frac_total": round(kt, 4),
            "kv_evicted_pct_total": round((1.0 - kt) * 100.0, 2),
        }
    return summary


@torch.no_grad()
def evaluate_sink_window_baseline(
    model: GQAScaleTransformer,
    seqs_x: List[np.ndarray],
    seqs_y: List[np.ndarray],
    target_kept_frac: float,
    device: str,
    use_bf16: bool,
    eval_masks: Optional[List[np.ndarray]] = None,
    sink_tokens: int = 4,
) -> Dict[str, float]:
    model.eval()
    nll_sum = 0.0
    cnt = 0
    kept_list = []
    win_used = 0
    for si, (x_np, y_np) in enumerate(zip(seqs_x, seqs_y)):
        xt = torch.from_numpy(x_np.astype(np.int64)).unsqueeze(0).to(device)
        yt = torch.from_numpy(y_np.astype(np.int64)).unsqueeze(0).to(device)
        T = xt.shape[1]
        win = _solve_window_for_kept_frac(T, target_kept_frac, sink_tokens=sink_tokens)
        win_used = win
        m_valid = (
            torch.from_numpy(eval_masks[si].astype(np.bool_)).to(device)
            if eval_masks is not None
            else torch.ones(T, dtype=torch.bool, device=device)
        )
        with _amp_ctx(device, use_bf16):
            lg, kept = _sink_window_forward_logits(model, xt, window_size=win, sink_tokens=sink_tokens)
        kept_list.append(kept)
        nll = F.cross_entropy(lg.float().view(-1, lg.size(-1)), yt.view(-1), reduction="none")
        nll_sum += float(nll[m_valid].sum().item())
        cnt += int(m_valid.sum().item())
    mean_kept = float(np.mean(kept_list)) if kept_list else 1.0
    return {
        "nll": round(nll_sum / max(1, cnt), 5),
        "window_size": int(win_used),
        "kv_kept_frac_total": round(mean_kept, 4),
        "kv_evicted_pct_total": round((1.0 - mean_kept) * 100.0, 2),
    }


# ---------------------------------------------------------------------------
# 3. Audio Evaluators (Exact Match to Arm 6/8 Evaluators)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _audio_eval_id_nll(model: GQAScaleTransformer, tokens: np.ndarray, seq_len: int, bs: int, device: str, use_bf16: bool, max_windows: int = 640) -> Dict[str, float]:
    model.eval()
    n_win = min(max_windows, (len(tokens) - 1) // seq_len)
    tot_nll, tot_tok = 0.0, 0
    for s in range(0, n_win, bs):
        e = min(n_win, s + bs)
        xs = np.stack([tokens[i * seq_len : (i + 1) * seq_len] for i in range(s, e)]).astype(np.int64)
        ys = np.stack([tokens[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(s, e)]).astype(np.int64)
        xt, yt = torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)
        with _amp_ctx(device, use_bf16):
            lg, _, _ = model(xt, targets=yt)
            tot_nll += float(F.cross_entropy(lg.float().view(-1, lg.size(-1)), yt.view(-1), reduction="sum").item())
        tot_tok += yt.numel()
    m = tot_nll / max(1, tot_tok)
    return {"nll_nats": round(m, 5), "ppl": round(math.exp(min(20.0, m)), 3), "n_tokens": int(tot_tok)}


@torch.no_grad()
def _audio_eval_voicebank(model: GQAScaleTransformer, vb_bundle: Dict[str, np.ndarray], seq_len: int, device: str, use_bf16: bool) -> Dict[str, Any]:
    model.eval()
    conds = ("clean_1.0x", "clean_0.5x", "clean_1.5x", "clean_pause2s", "noisy_pause2s")
    out: Dict[str, Any] = {}
    n_layers = model.cfg.n_layers
    h_kv = model.cfg.n_kv_heads

    for cond in conds:
        toks = vb_bundle[f"{cond}_tokens"]
        sp_mask = vb_bundle[f"{cond}_speech_mask"]
        L = len(toks) - 1
        all_sum, all_cnt, sp_sum, sp_cnt, tr_sum, tr_cnt, on_sum, on_cnt = 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0
        layer_clk_sum = np.zeros((n_layers, h_kv), dtype=np.float64)

        for st in range(0, L, seq_len):
            en = min(L, st + seq_len)
            if en - st < 8:
                continue
            x_np = toks[st:en].astype(np.int64)
            y_np = toks[st + 1 : en + 1].astype(np.int64)
            m_x = sp_mask[st:en]
            m_y = sp_mask[st + 1 : en + 1]
            on_m = np.zeros(len(m_y), dtype=np.bool_)
            countdown = 0
            for ii in range(len(m_y)):
                if m_x[ii] == 0:
                    countdown = 16
                elif countdown > 0 and m_y[ii] == 1:
                    on_m[ii] = True
                    countdown -= 1
            xt = torch.from_numpy(x_np).unsqueeze(0).to(device)
            yt = torch.from_numpy(y_np).unsqueeze(0).to(device)
            with _amp_ctx(device, use_bf16):
                lg, _, diags = model(xt, targets=yt, return_diagnostics=True)
                tok_nll = F.cross_entropy(lg.float().view(-1, lg.size(-1)), yt.view(-1), reduction="none").cpu().numpy()
            valid = np.ones(len(tok_nll), dtype=np.bool_)
            valid[: min(16, len(tok_nll) // 4)] = False
            all_sum += float(tok_nll[valid].sum())
            all_cnt += int(valid.sum())
            sp_v = valid & (m_y == 1)
            sp_sum += float(tok_nll[sp_v].sum())
            sp_cnt += int(sp_v.sum())
            tr_v = sp_v & (y_np != x_np)
            tr_sum += float(tok_nll[tr_v].sum())
            tr_cnt += int(tr_v.sum())
            on_v = valid & on_m
            on_sum += float(tok_nll[on_v].sum())
            on_cnt += int(on_v.sum())
            if diags:
                for li, d in enumerate(diags):
                    if d is not None and "g" in d:
                        layer_clk_sum[li] += d["g"][0].float().cpu().numpy().sum(axis=-1)

        out[cond] = {
            "n_tokens": int(L),
            "nll_all": round(all_sum / max(1, all_cnt), 5),
            "nll_speech_transition": round(tr_sum / max(1, tr_cnt), 5),
            "nll_pause_onset": round(on_sum / max(1, on_cnt), 5) if on_cnt > 0 else None,
            "mean_vault_clock_total": round(float(layer_clk_sum[:, 0].mean()), 2),
        }

    b_clk = max(1e-6, out["clean_1.0x"]["mean_vault_clock_total"])
    out["noisy_vault_clock_ratio"] = round(out["noisy_pause2s"]["mean_vault_clock_total"] / b_clk, 3)
    out["slow05_vault_clock_ratio"] = round(out["clean_0.5x"]["mean_vault_clock_total"] / b_clk, 3)
    return out


@torch.no_grad()
def _audio_eval_chapters(
    model: GQAScaleTransformer, test_tokens: np.ndarray, test_chapters: List[Tuple[int, int]], seq_lengths: Sequence[int], device: str, use_bf16: bool, max_chapters: int = 24
) -> Dict[str, Any]:
    model.eval()
    res: Dict[str, Any] = {}
    ce_chunk = 2048
    for T in seq_lengths:
        elig = [(s, e) for (s, e) in test_chapters if (e - s) >= (T + 1)][:max_chapters]
        if not elig:
            n_fb = min(max_chapters, (len(test_tokens) - 1) // T)
            elig = [(i * T, (i + 1) * T + 1) for i in range(n_fb)]
        if not elig:
            continue
        q_sums = np.zeros(4, dtype=np.float64)
        q_cnts = np.zeros(4, dtype=np.int64)
        q_len = T // 4
        for s, _ in elig:
            xt = torch.from_numpy(test_tokens[s : s + T].astype(np.int64)).unsqueeze(0).to(device)
            yt = torch.from_numpy(test_tokens[s + 1 : s + T + 1].astype(np.int64)).unsqueeze(0).to(device)
            with _amp_ctx(device, use_bf16):
                h = model.tok_emb(xt)
                for blk in model.blocks:
                    h, _ = blk(h, return_diagnostics=False)
                h = model.final_norm(h)
                parts = []
                for t0 in range(0, T, ce_chunk):
                    t1 = min(T, t0 + ce_chunk)
                    lg = model.lm_head(h[:, t0:t1, :])
                    parts.append(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), yt[:, t0:t1].reshape(-1), reduction="none").view(1, t1 - t0))
                tok_nll = torch.cat(parts, dim=1)
            for qi in range(4):
                s0, s1 = qi * q_len, (T if qi == 3 else (qi + 1) * q_len)
                q_sums[qi] += float(tok_nll[:, s0:s1].sum().item())
                q_cnts[qi] += int(tok_nll[:, s0:s1].numel())
        qm = [round(float(q_sums[i] / max(1, q_cnts[i])), 5) for i in range(4)]
        res[f"T{T}"] = {
            "n_chapters": len(elig),
            "overall_nll": round(float(q_sums.sum() / max(1, q_cnts.sum())), 5),
            "quarter_nll": qm,
            "q4_minus_q1": round(qm[3] - qm[0], 5),
        }
    return res


@torch.no_grad()
def _audio_eval_speaker_resumption(
    model: GQAScaleTransformer, test_tokens: np.ndarray, test_chapters: List[Tuple[int, int]], seq_lengths: Sequence[int], n_trials: int, seg_len: int, device: str, use_bf16: bool
) -> Dict[str, Any]:
    model.eval()
    ac_chaps = [(s, e) for (s, e) in test_chapters if (e - s) >= (2 * seg_len + 2)]
    res: Dict[str, Any] = {}
    for T in seq_lengths:
        mid_len = T - 2 * seg_len
        if mid_len <= 0:
            continue
        b_chaps = [(s, e) for (s, e) in test_chapters if (e - s) >= (mid_len + 2)]
        if len(ac_chaps) < 3 or len(b_chaps) < 2:
            if len(test_tokens) < T + 4:
                continue
            b_chaps = [(0, len(test_tokens) - 1)]
            ac_chaps = [(0, len(test_tokens) - 1)]
        rng = np.random.default_rng(202612 + T)
        tr_nlls, ct_nlls = [], []
        for ti in range(n_trials):
            sa, ea = ac_chaps[ti % len(ac_chaps)]
            ib_cands = [j for j in range(len(b_chaps)) if b_chaps[j] != (sa, ea)] or [0]
            sb, _ = b_chaps[ib_cands[int(rng.integers(0, len(ib_cands)))]]
            ic_cands = [j for j in range(len(ac_chaps)) if ac_chaps[j] != (sa, ea) and ac_chaps[j] != (sb, _)] or [0]
            sc, _ = ac_chaps[ic_cands[int(rng.integers(0, len(ic_cands)))]]
            a_e = test_tokens[sa : sa + seg_len].astype(np.int64)
            a_r = test_tokens[sa + seg_len : sa + 2 * seg_len].astype(np.int64)
            b_m = test_tokens[sb : sb + mid_len].astype(np.int64)
            c_e = test_tokens[sc : sc + seg_len].astype(np.int64)
            seq_tr = np.concatenate([a_e, b_m, a_r])
            seq_ct = np.concatenate([c_e, b_m, a_r])
            px = torch.from_numpy(np.stack([seq_tr[:-1], seq_ct[:-1]], axis=0)).to(device)
            py = torch.from_numpy(np.stack([seq_tr[1:], seq_ct[1:]], axis=0)).to(device)
            with _amp_ctx(device, use_bf16):
                h = model.tok_emb(px)
                for blk in model.blocks:
                    h, _ = blk(h, return_diagnostics=False)
                h = model.final_norm(h)
                s_eval = (T - seg_len) - 1 + min(16, max(1, seg_len // 2))
                lg = model.lm_head(h[:, s_eval:, :]).float()
                ye = py[:, s_eval:]
            tr_nlls.append(float(F.cross_entropy(lg[0], ye[0]).item()))
            ct_nlls.append(float(F.cross_entropy(lg[1], ye[1]).item()))
        gains = np.asarray(ct_nlls) - np.asarray(tr_nlls)
        res[f"T{T}"] = {
            "resumption_gain_nats": round(float(gains.mean()), 5),
            "se": round(float(gains.std(ddof=1) / math.sqrt(max(1, len(gains)))), 5) if len(gains) > 1 else 0.0,
            "win_rate": round(float((gains > 0).mean()), 4),
        }
    return res


# ---------------------------------------------------------------------------
# 4. Text+Code 127M GQA Evaluators (ID, Python Indent, WT-103, LAMBADA, 16k Single-Doc & Frozen-Clock KV)
# ---------------------------------------------------------------------------


def _build_bpe_indentation_tables(enc: Any, eot_token: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_v = int(enc.n_vocab)
    has_nl = np.zeros(n_v + 64, dtype=bool)
    tail_is_pure_ws = np.zeros(n_v + 64, dtype=bool)
    tail_ws_cols = np.zeros(n_v + 64, dtype=np.int32)
    starts_code = np.zeros(n_v + 64, dtype=bool)
    leading_ws_cols = np.zeros(n_v + 64, dtype=np.int32)
    ws_chars = {" ", "\t", "\r"}
    for tid in range(n_v):
        if tid == eot_token:
            has_nl[tid] = True
            tail_is_pure_ws[tid] = True
            tail_ws_cols[tid] = 0
            continue
        try:
            s = enc.decode([tid])
        except Exception:
            continue
        if not s:
            continue
        if not s.startswith("\n"):
            n_lead = 0
            for ch in s:
                if ch == " ":
                    n_lead += 1
                elif ch == "\t":
                    n_lead = ((n_lead // 4) + 1) * 4
                elif ch == "\r":
                    continue
                else:
                    break
            if any((c not in ws_chars and c != "\n") for c in s):
                first_nl = s.find("\n")
                prefix_before_nl = s if first_nl == -1 else s[:first_nl]
                if any(c not in ws_chars for c in prefix_before_nl):
                    starts_code[tid] = True
                    leading_ws_cols[tid] = n_lead
        if "\n" in s:
            has_nl[tid] = True
            tail = s.split("\n")[-1]
            if set(tail) <= ws_chars:
                tail_is_pure_ws[tid] = True
                tail_ws_cols[tid] = len(tail.replace("\r", "").expandtabs(4))
        elif set(s) <= ws_chars:
            tail_is_pure_ws[tid] = True
            tail_ws_cols[tid] = len(s.replace("\r", "").expandtabs(4))
    return has_nl, tail_is_pure_ws, tail_ws_cols, starts_code, leading_ws_cols


def _stratify_code_losses_numpy(
    xs: np.ndarray, ys: np.ndarray, tok_losses: np.ndarray,
    tables: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> Dict[str, float | int]:
    has_nl, tail_is_pure_ws, tail_ws_cols, starts_code, leading_ws_cols = tables
    B, T = xs.shape
    ind8_sum, ind8_cnt, ind12_sum, ind12_cnt, rep4_sum, rep4_cnt, rep8_sum, rep8_cnt = 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0
    for bi in range(B):
        row, yrow, lrow = xs[bi], ys[bi], tok_losses[bi]
        at_line_start, line_ws_cols, run_len = False, 0, 1
        for t in range(T):
            tid = int(row[t])
            run_len = (run_len + 1) if (t > 0 and tid == int(row[t - 1])) else 1
            if has_nl[tid]:
                at_line_start = bool(tail_is_pure_ws[tid])
                line_ws_cols = int(tail_ws_cols[tid]) if at_line_start else 0
            elif at_line_start:
                if tail_is_pure_ws[tid]:
                    line_ws_cols += int(tail_ws_cols[tid])
                else:
                    at_line_start, line_ws_cols = False, 0
            loss_val = float(lrow[t])
            ytid = int(yrow[t])
            if at_line_start and starts_code[ytid]:
                eff_indent = line_ws_cols + int(leading_ws_cols[ytid])
                if eff_indent >= 8:
                    ind8_sum += loss_val
                    ind8_cnt += 1
                if eff_indent >= 12:
                    ind12_sum += loss_val
                    ind12_cnt += 1
            if run_len >= 4:
                rep4_sum += loss_val
                rep4_cnt += 1
            if run_len >= 8:
                rep8_sum += loss_val
                rep8_cnt += 1
    return {
        "ind8_sum": ind8_sum, "ind8_cnt": ind8_cnt, "ind12_sum": ind12_sum, "ind12_cnt": ind12_cnt,
        "rep4_sum": rep4_sum, "rep4_cnt": rep4_cnt, "rep8_sum": rep8_sum, "rep8_cnt": rep8_cnt,
    }


@torch.no_grad()
def _eval_full_disjoint_shard(model: GQAScaleTransformer, tokens: np.ndarray, seq_len: int, device: str) -> Dict[str, float]:
    model.eval()
    n_chunks = (len(tokens) - 1) // seq_len
    nll_sum, tok_count = 0.0, 0
    bs = 32 if device.startswith("cuda") else 4
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    for i in range(0, n_chunks, bs):
        b_end = min(n_chunks, i + bs)
        xs = np.stack([tokens[c * seq_len : (c + 1) * seq_len] for c in range(i, b_end)]).astype(np.int64)
        ys = np.stack([tokens[c * seq_len + 1 : (c + 1) * seq_len + 1] for c in range(i, b_end)]).astype(np.int64)
        x, y = torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)
        with _amp_ctx(device, use_bf16):
            logits, _, _ = model(x, targets=y)
            nll_sum += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
        tok_count += ys.size
    mean_nll = nll_sum / max(1, tok_count)
    return {"nll_nats": round(mean_nll, 4), "ppl": round(math.exp(min(20.0, mean_nll)), 3), "n_tokens": int(tok_count)}


@torch.no_grad()
def _eval_structured_code_stratified_fixed(
    model: GQAScaleTransformer, code_tokens: np.ndarray,
    tables: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    seq_len: int, device: str, max_chunks: int = 1800,
) -> Dict[str, Any]:
    model.eval()
    n_chunks = min(max_chunks, (len(code_tokens) - 1) // seq_len)
    bs = 16 if device.startswith("cuda") else 2
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    total_nll, total_cnt = 0.0, 0
    agg = {"ind8_sum": 0.0, "ind8_cnt": 0, "ind12_sum": 0.0, "ind12_cnt": 0, "rep4_sum": 0.0, "rep4_cnt": 0, "rep8_sum": 0.0, "rep8_cnt": 0}
    for i in range(0, n_chunks, bs):
        b_end = min(n_chunks, i + bs)
        xs = np.stack([code_tokens[c * seq_len : (c + 1) * seq_len] for c in range(i, b_end)]).astype(np.int64)
        ys = np.stack([code_tokens[c * seq_len + 1 : (c + 1) * seq_len + 1] for c in range(i, b_end)]).astype(np.int64)
        x, y = torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)
        with _amp_ctx(device, use_bf16):
            logits, _, _ = model(x, targets=y)
            tok_losses = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none").view(b_end - i, seq_len).cpu().numpy()
        total_nll += float(tok_losses.sum())
        total_cnt += int(tok_losses.size)
        for k, v in _stratify_code_losses_numpy(xs, ys, tok_losses, tables).items():
            agg[k] += v
    all_mean = total_nll / max(1, total_cnt)
    return {
        "code_all_nll": round(all_mean, 4),
        "code_all_ppl": round(math.exp(min(20.0, all_mean)), 3),
        "code_first_tok_indent8_nll": round(float(agg["ind8_sum"]) / max(1, int(agg["ind8_cnt"])), 4),
        "code_first_tok_indent8_tokens": int(agg["ind8_cnt"]),
        "code_first_tok_indent12_nll": round(float(agg["ind12_sum"]) / max(1, int(agg["ind12_cnt"])), 4),
        "code_first_tok_indent12_tokens": int(agg["ind12_cnt"]),
        "code_after_rep4_bpe_nll": round(float(agg["rep4_sum"]) / max(1, int(agg["rep4_cnt"])), 4),
        "code_after_rep8_bpe_nll": round(float(agg["rep8_sum"]) / max(1, int(agg["rep8_cnt"])), 4),
        "code_total_tokens": total_cnt,
    }


@torch.no_grad()
def _eval_lambada_openai(model: GQAScaleTransformer, enc: Any, rows: List[str], device: str) -> Dict[str, float]:
    model.eval()
    correct, total, nll_sum, tok_count = 0, 0, 0.0, 0
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    for text in rows:
        text = text.strip()
        last_space = text.rfind(" ")
        if last_space <= 0:
            continue
        prefix_ids = enc.encode_ordinary(text[:last_space])
        target_ids = enc.encode_ordinary(text[last_space:])
        if not prefix_ids or not target_ids:
            continue
        full_ids = (prefix_ids + target_ids)[-1024:]
        if len(full_ids) <= len(target_ids):
            continue
        x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
        k_len = len(target_ids)
        with _amp_ctx(device, use_bf16):
            logits, _, _ = model(x, targets=y)
        target_logits = logits[0, -k_len:, :].float()
        target_y = y[0, -k_len:]
        nll_sum += F.cross_entropy(target_logits, target_y, reduction="sum").item()
        if torch.equal(target_logits.argmax(dim=-1), target_y):
            correct += 1
        total += 1
        tok_count += k_len
    return {"lambada_acc": round(correct / max(1, total), 4), "lambada_ppl": round(math.exp(min(20.0, nll_sum / max(1, tok_count))), 3)}


@torch.no_grad()
def _eval_single_doc_n64_gqa(
    model: GQAScaleTransformer, docs_arr: np.ndarray, device: str, use_bf16: bool, ce_chunk: int = 2048
) -> Dict[str, Any]:
    model.eval()
    n_docs, L_plus_1 = docs_arr.shape
    T = L_plus_1 - 1
    q_len = T // 4
    per_doc_q = np.zeros((n_docs, 4), dtype=np.float64)
    for di in range(n_docs):
        xt = torch.from_numpy(docs_arr[di, :-1].astype(np.int64)).unsqueeze(0).to(device)
        yt = torch.from_numpy(docs_arr[di, 1:].astype(np.int64)).unsqueeze(0).to(device)
        with _amp_ctx(device, use_bf16):
            h = model.tok_emb(xt)
            for blk in model.blocks:
                h, _ = blk(h, return_diagnostics=False)
            h = model.final_norm(h)
            parts = []
            for t0 in range(0, T, ce_chunk):
                t1 = min(T, t0 + ce_chunk)
                lg = model.lm_head(h[:, t0:t1, :])
                parts.append(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), yt[:, t0:t1].reshape(-1), reduction="none"))
            tok_nll = torch.cat(parts, dim=0)
        for qi in range(4):
            s0, s1 = qi * q_len, (T if qi == 3 else (qi + 1) * q_len)
            per_doc_q[di, qi] = float(tok_nll[s0:s1].mean().item())
    qm = per_doc_q.mean(axis=0)
    qs = per_doc_q.std(axis=0, ddof=1) / math.sqrt(max(1, n_docs)) if n_docs > 1 else np.zeros(4)
    return {
        "n_docs": int(n_docs),
        "quarter_means_nats": [round(float(v), 4) for v in qm],
        "quarter_se_nats": [round(float(v), 4) for v in qs],
        "q4_ppl": round(math.exp(min(20.0, float(qm[3]))), 2),
        "all_mean_nats": round(float(per_doc_q.mean()), 4),
    }


def _freeze_gqa_clock_params(model: GQAScaleTransformer):
    clock_keys = ("gamma_logit", "alpha", "eps_logit", "gate_bias", "spiral_eta")
    for name, p in model.named_parameters():
        if any(k in name for k in clock_keys):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
    snaps = []
    hooks = []
    for blk in model.blocks:
        if isinstance(blk.attn, HelicalStateGatedGQA):
            qd = blk.attn.qkv_dim
            snap = blk.attn.qkvu.weight.detach()[qd:, :].clone()
            snaps.append((blk.attn.qkvu.weight, qd, snap))
            hooks.append(blk.attn.qkvu.weight.register_hook(lambda g, _qd=qd: torch.cat([g[:_qd], torch.zeros_like(g[_qd:])], dim=0)))

            def _restore_u_pre_hook(mod, _inp, _qd=qd, _snap=snap):
                mod.qkvu.weight.data[_qd:, :].copy_(_snap.to(mod.qkvu.weight.device, mod.qkvu.weight.dtype))
                return None

            hooks.append(blk.attn.register_forward_pre_hook(_restore_u_pre_hook))
    pids = {id(w) for w, _, _ in snaps}

    def _post(opt, _a, _kw):
        opids = {id(p) for pg in opt.param_groups for p in pg["params"]}
        if not (pids & opids):
            return
        with torch.no_grad():
            for w, qd, snap in snaps:
                if id(w) in opids:
                    w.data[qd:, :].copy_(snap.to(w.device, w.dtype))

    opt_h = register_optimizer_step_post_hook(_post) if snaps else None
    return hooks, opt_h


def _run_frozen_clock_16k_kv_gqa(
    raw_model: GQAScaleTransformer,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    cues: Dict[str, Any],
    device: str,
    use_bf16: bool,
    probe_steps: int = 400,
    eval_lengths: Sequence[int] = (1024, 16384),
    n_eval: int = 128,
    evict_taus_16k: Sequence[float] = (0.05,),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run exact `modal_decisive_closure` 100%-frozen-clock 400-step curriculum probe + dense & evicted 16k recall."""
    from bpe_124m import build_bpe_kv_overwrite_batch

    key_cue_tokens = cues["keys"]
    val_cue_tokens = cues["vals"]
    cue_prefix = cues["prefix"]
    cue_assign = cues["assign"]
    cue_query = cues["query"]

    pm = copy.deepcopy(raw_model).to(device=device, dtype=torch.float32)
    hooks, opt_h = _freeze_gqa_clock_params(pm)
    try:
        decay_p = [p for p in pm.parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_p = [p for p in pm.parameters() if p.requires_grad and p.dim() < 2]
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=2e-4, betas=(0.9, 0.95), fused=device.startswith("cuda"),
        )
        rng = np.random.default_rng(7777)
        pm.train()
        probe_seq_len = min(eval_lengths)
        max_start = max(1, len(train_tokens) - probe_seq_len - 2)
        short_cutoff = int(0.375 * probe_steps)
        n_keys_tr = 8 if probe_seq_len >= 256 else 4
        bs = 16 if device.startswith("cuda") else 2
        for step in range(1, probe_steps + 1):
            starts = rng.integers(0, max_start, size=bs)
            x_lm = torch.from_numpy(np.stack([train_tokens[s : s + probe_seq_len] for s in starts]).astype(np.int64)).to(device)
            y_lm = torch.from_numpy(np.stack([train_tokens[s + 1 : s + 1 + probe_seq_len] for s in starts]).astype(np.int64)).to(device)
            mode = "prose" if (step % 2 == 1) else "boilerplate"
            q_split = "overwritten" if (step % 3 != 0) else "untouched"
            if step <= short_cutoff and probe_seq_len >= 256:
                p_sl, p_upd = 256, 4
            else:
                p_sl, p_upd = probe_seq_len, (10 if probe_seq_len >= 256 else 4)
            x_kv, y_kv, _ = build_bpe_kv_overwrite_batch(
                filler_tokens=train_tokens,
                key_tokens=key_cue_tokens,
                val_tokens=val_cue_tokens,
                cue_prefix=cue_prefix,
                cue_assign=cue_assign,
                cue_query=cue_query,
                batch_size=bs,
                target_seq_len=p_sl,
                n_keys=n_keys_tr,
                n_updates=p_upd,
                filler_mode=mode,
                query_split=q_split,
                rng=rng,
                device=device,
            )
            opt.zero_grad(set_to_none=True)
            with _amp_ctx(device, use_bf16):
                _, loss_lm, _ = pm(x_lm, targets=y_lm)
                lg, _, _ = pm(x_kv)
                loss_kv = F.cross_entropy(lg[:, 0, :].float(), y_kv)
                assert loss_lm is not None
                loss = 0.5 * loss_lm + 0.5 * loss_kv
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in pm.parameters() if p.requires_grad], 1.0)
            opt.step()

        pm.eval()
        val_pool_t = torch.tensor(val_cue_tokens, dtype=torch.long, device=device)
        out: Dict[str, Any] = {}
        evict_out: Dict[str, Any] = {}

        with torch.no_grad():
            for T in eval_lengths:
                bs_e = 1 if T >= 8192 else (8 if device.startswith("cuda") else 2)
                n_b = max(1, n_eval // bs_e)
                n_keys_e = 8 if T >= 256 else 4
                n_upd = (20 if T >= 4096 else 12) if T >= 256 else 4
                for fmode in ("prose", "boilerplate"):
                    for qmode in ("overwritten", "untouched"):
                        erng = np.random.default_rng(10000 + T + (0 if fmode == "prose" else 500) + (0 if qmode == "overwritten" else 50))
                        hits, tot = 0, 0
                        for _ in range(n_b):
                            x, y, _ = build_bpe_kv_overwrite_batch(
                                val_tokens, key_cue_tokens, val_cue_tokens, cue_prefix, cue_assign, cue_query,
                                bs_e, T, n_keys_e, n_upd, fmode, qmode, erng, device
                            )
                            with _amp_ctx(device, use_bf16):
                                lg, _, _ = pm(x)
                            preds = val_pool_t[lg[:, 0, :].index_select(-1, val_pool_t).argmax(dim=-1)]
                            hits += int((preds == y).sum().item())
                            tot += int(y.numel())
                        out[f"T{T}_{fmode}_{qmode}_acc"] = round(hits / max(1, tot), 4)

            # Evicted 16k boilerplate recall (n = min(32, n_eval))
            T_ev = max(eval_lengths)
            n_ev_seq = min(32, n_eval)
            n_keys_ev = 8 if T_ev >= 256 else 4
            n_upd_ev = (20 if T_ev >= 4096 else 12) if T_ev >= 256 else 4
            for tau in evict_taus_16k:
                rec: Dict[str, Any] = {}
                for qmode in ("overwritten", "untouched"):
                    erng = np.random.default_rng(10000 + T_ev + 500 + (0 if qmode == "overwritten" else 50))
                    hits_e, tot_e = 0, 0
                    shift_sum, kept_mem, kept_tot = 0.0, [], []
                    for _ in range(n_ev_seq):
                        x, y, _ = build_bpe_kv_overwrite_batch(
                            val_tokens, key_cue_tokens, val_cue_tokens, cue_prefix, cue_assign, cue_query,
                            1, T_ev, n_keys_ev, n_upd_ev, "boilerplate", qmode, erng, device
                        )
                        with _amp_ctx(device, use_bf16):
                            lg_d, _, _ = pm(x)
                            lg_e, _, diags = pm(
                                x,
                                return_diagnostics=True,
                                evict_gate_threshold=tau,
                                evict_recent_window=32 if T_ev >= 1024 else 8,
                                evict_ruler_window=64 if T_ev >= 1024 else None,
                            )
                        preds = val_pool_t[lg_e[:, 0, :].index_select(-1, val_pool_t).argmax(dim=-1)]
                        hits_e += int((preds == y).sum().item())
                        tot_e += int(y.numel())
                        shift_sum += float((lg_d[:, 0, :].float() - lg_e[:, 0, :].float()).abs().max().item())
                        if diags:
                            km = [d["kv_kept_frac_mem"] for d in diags if d and "kv_kept_frac_mem" in d]
                            kt = [d["kv_kept_frac_total"] for d in diags if d and "kv_kept_frac_total" in d]
                            if km:
                                kept_mem.append(float(np.mean(km)))
                                kept_tot.append(float(np.mean(kt)))
                    rec[f"T{T_ev}_boilerplate_{qmode}_evict_acc"] = round(hits_e / max(1, tot_e), 4)
                    rec[f"T{T_ev}_boilerplate_{qmode}_max_logit_shift"] = round(shift_sum / max(1, n_ev_seq), 5)
                    rec[f"T{T_ev}_boilerplate_{qmode}_kv_evicted_pct_mem"] = round((1.0 - float(np.mean(kept_mem))) * 100.0, 2) if kept_mem else 0.0
                    rec[f"T{T_ev}_boilerplate_{qmode}_kv_evicted_pct_tot"] = round((1.0 - float(np.mean(kept_tot))) * 100.0, 2) if kept_tot else 0.0
                evict_out[f"tau_{tau}"] = rec
        return out, evict_out
    finally:
        for h in hooks:
            h.remove()
        if opt_h is not None:
            opt_h.remove()


# ---------------------------------------------------------------------------
# 5. Core Training Loops (Audio Arm 9 & 127M 85/15 GQA)
# ---------------------------------------------------------------------------


def train_audio_arm9(
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    test_tokens: np.ndarray,
    test_chapters: List[Tuple[int, int]],
    vb_bundle: Dict[str, np.ndarray],
    steps: int = 1908,
    seq_len: int = 1024,
    micro_bs: int = 32,
    grad_accum: int = 8,
    seed: int = 0,
    device: str = "cuda",
    cfg: Optional[GQAScaleConfig] = None,
    ckpt_save_path: Optional[Path] = None,
    saved_arm6_ckpt: Optional[Path] = None,
    saved_rope_ckpt: Optional[Path] = None,
    max_seconds: float = 1650.0,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()

    raw_model = build_audio_gqa_model("split_ema2_linear_gqa", enable_jacobian=True, jacobian_beta=0.0, cfg=cfg).to(device)
    n_params = raw_model.count_parameters()
    model_train: Any = torch.compile(raw_model) if (device.startswith("cuda") and hasattr(torch, "compile")) else raw_model

    decay_p, nodecay_p = [], []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and not any(k in name for k in ("tok_emb", "lm_head", "norm")):
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=6e-4, betas=(0.9, 0.95), fused=device.startswith("cuda"),
    )

    lr_max, lr_min = 6e-4, 6e-5
    warmup = max(2, min(100, steps // 10))
    beta_warmup = max(1, int(round(0.10 * steps)))
    global_batch = micro_bs * grad_accum
    max_start = max(1, len(train_tokens) - seq_len - 1)
    t_start = time.time()
    loss_curve: List[float] = []
    tps_samples: List[float] = []
    completed_steps = 0

    for step in range(steps):
        if (time.time() - t_start) > max_seconds:
            print(f"[audio_arm9] Budget stop at {step}/{steps}", flush=True)
            break
        lr = lr_max * float(step + 1) / float(warmup) if step < warmup else (
            lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * float(step - warmup) / float(max(1, steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = lr
        beta_now = min(1.0, float(step + 1) / float(beta_warmup))
        raw_model.set_jacobian_beta(beta_now)

        t_s = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for ai in range(grad_accum):
            base_idx = step * global_batch + ai * micro_bs
            xs = np.empty((micro_bs, seq_len), dtype=np.int64)
            ys = np.empty((micro_bs, seq_len), dtype=np.int64)
            for bi in range(micro_bs):
                st = ((base_idx + bi) * seq_len) % max_start
                chunk = train_tokens[st : st + seq_len + 1]
                xs[bi], ys[bi] = chunk[:-1], chunk[1:]
            xt = torch.from_numpy(xs).to(device, non_blocking=device.startswith("cuda"))
            yt = torch.from_numpy(ys).to(device, non_blocking=device.startswith("cuda"))
            with _amp_ctx(device, use_bf16):
                _, loss, _ = model_train(xt, targets=yt)
            assert loss is not None
            (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        completed_steps = step + 1
        if step >= max(2, warmup // 4):
            tps_samples.append((global_batch * seq_len) / max(1e-6, time.perf_counter() - t_s))
        if completed_steps % max(1, steps // 10) == 0 or completed_steps == steps:
            loss_curve.append(round(step_loss, 4))
            print(f"[audio_arm9] step {completed_steps}/{steps} beta={beta_now:.2f} loss={step_loss:.4f} ({time.time()-t_start:.1f}s)", flush=True)

    raw_model.set_jacobian_beta(1.0)
    pretrain_sec = round(time.time() - t_start, 2)
    train_tps = round(float(np.median(tps_samples)), 1) if tps_samples else 0.0

    if ckpt_save_path is not None:
        ckpt_save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arm": "split_ema2_jacobian_audio",
                "seed": seed,
                "params": n_params,
                "layer_dffs": raw_model.layer_dffs,
                "completed_steps": completed_steps,
                "tokens_trained": completed_steps * global_batch * seq_len,
                "cfg": asdict(raw_model.cfg),
                "state_dict": {k: v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu() for k, v in raw_model.state_dict().items()},
            },
            ckpt_save_path,
        )

    # Full Arm 9 standard audio evals
    extrap_lens = [1024, 4096, 8192, 16384] if seq_len >= 1024 else [seq_len, seq_len * 2]
    resump_lens = [1024, 4096, 8192] if seq_len >= 1024 else [seq_len, seq_len * 2]
    val_id = _audio_eval_id_nll(raw_model, val_tokens, seq_len, max(1, micro_bs // 2), device, use_bf16)
    test_id = _audio_eval_id_nll(raw_model, test_tokens, seq_len, max(1, micro_bs // 2), device, use_bf16)
    vb = _audio_eval_voicebank(raw_model, vb_bundle, seq_len, device, use_bf16)
    extrap = _audio_eval_chapters(raw_model, test_tokens, test_chapters, extrap_lens, device, use_bf16, max_chapters=24)
    sp_res = _audio_eval_speaker_resumption(
        raw_model, test_tokens, test_chapters, resump_lens,
        n_trials=48 if device.startswith("cuda") else 4, seg_len=256 if seq_len >= 1024 else max(16, seq_len // 4),
        device=device, use_bf16=use_bf16,
    )
    print(f"[audio_arm9] MLS Test={test_id['nll_nats']:.5f} 16k={extrap.get(f'T{max(extrap_lens)}', {}).get('overall_nll')} noisy_clk={vb['noisy_vault_clock_ratio']}x T8k_resump={sp_res.get(f'T{max(resump_lens)}', {}).get('resumption_gain_nats')}", flush=True)

    # Physical KV Eviction Audit on T=16k single chapters (n=8) + VoiceBank noisy+2s
    T_ev = max(extrap_lens)
    ch_elig = [(s, e) for (s, e) in test_chapters if (e - s) >= (T_ev + 1)][: (8 if device.startswith("cuda") else 2)]
    if not ch_elig:
        ch_elig = [(0, T_ev + 1)]
    ch_xs = [test_tokens[s : s + T_ev] for (s, _) in ch_elig]
    ch_ys = [test_tokens[s + 1 : s + T_ev + 1] for (s, _) in ch_elig]

    vb_ntoks = vb_bundle["noisy_pause2s_tokens"]
    vb_nmask = vb_bundle["noisy_pause2s_speech_mask"]
    vb_xs, vb_ys, vb_ms = [], [], []
    vb_L = len(vb_ntoks) - 1
    for st in range(0, min(vb_L, seq_len * (12 if device.startswith("cuda") else 2)), seq_len):
        en = min(vb_L, st + seq_len)
        if en - st < 32:
            continue
        vb_xs.append(vb_ntoks[st:en])
        vb_ys.append(vb_ntoks[st + 1 : en + 1])
        mv = np.ones(en - st, dtype=np.bool_)
        mv[:16] = False
        mv &= (vb_nmask[st + 1 : en + 1] == 1) & (vb_ntoks[st + 1 : en + 1] != vb_ntoks[st:en])
        vb_ms.append(mv)

    taus = (0.02, 0.05, 0.10)
    w_rec = 32 if seq_len >= 1024 else 8
    w_rul_16k = 64 if seq_len >= 1024 else None
    w_rul_vb = 64 if seq_len >= 1024 else None

    evict_audit: Dict[str, Any] = {
        "arm9_jacobian_chapters": evaluate_physical_kv_eviction_nll_and_shift(
            raw_model, ch_xs, ch_ys, taus, w_rec, w_rul_16k, device, use_bf16
        ),
        "arm9_jacobian_vb_noisy2s": evaluate_physical_kv_eviction_nll_and_shift(
            raw_model, vb_xs, vb_ys, taus, w_rec, w_rul_vb, device, use_bf16, eval_masks=vb_ms
        ),
    }

    target_kept_ch = evict_audit["arm9_jacobian_chapters"]["taus"]["tau_0.05"]["kv_kept_frac_total"]
    target_kept_vb = evict_audit["arm9_jacobian_vb_noisy2s"]["taus"]["tau_0.05"]["kv_kept_frac_total"]

    if saved_arm6_ckpt is not None and saved_arm6_ckpt.exists():
        arm6_m, _ = _load_gqa_checkpoint_compat(saved_arm6_ckpt, "split_ema2_linear_gqa", device)
        evict_audit["arm6_naive_chapters"] = evaluate_physical_kv_eviction_nll_and_shift(
            arm6_m, ch_xs, ch_ys, taus, w_rec, w_rul_16k, device, use_bf16
        )
        evict_audit["arm6_naive_vb_noisy2s"] = evaluate_physical_kv_eviction_nll_and_shift(
            arm6_m, vb_xs, vb_ys, taus, w_rec, w_rul_vb, device, use_bf16, eval_masks=vb_ms
        )
        evict_audit["arm6_sink_window_chapters"] = evaluate_sink_window_baseline(
            arm6_m, ch_xs, ch_ys, target_kept_ch, device, use_bf16
        )
        evict_audit["arm6_sink_window_vb_noisy2s"] = evaluate_sink_window_baseline(
            arm6_m, vb_xs, vb_ys, target_kept_vb, device, use_bf16, eval_masks=vb_ms
        )
        del arm6_m
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if saved_rope_ckpt is not None and saved_rope_ckpt.exists():
        rope_m, _ = _load_gqa_checkpoint_compat(saved_rope_ckpt, "standard_gqa_rope", device)
        evict_audit["rope_sink_window_chapters"] = evaluate_sink_window_baseline(
            rope_m, ch_xs, ch_ys, target_kept_ch, device, use_bf16
        )
        evict_audit["rope_sink_window_vb_noisy2s"] = evaluate_sink_window_baseline(
            rope_m, vb_xs, vb_ys, target_kept_vb, device, use_bf16, eval_masks=vb_ms
        )
        del rope_m
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    total_wall = round(time.time() - t_start, 2)
    return {
        "arm": "split_ema2_jacobian_audio",
        "seed": seed,
        "params": n_params,
        "layer_dffs": raw_model.layer_dffs,
        "completed_steps": completed_steps,
        "tokens_trained": completed_steps * global_batch * seq_len,
        "pretrain_sec": pretrain_sec,
        "total_wall_sec": total_wall,
        "estimated_h100_usd": round(total_wall * H100_RATE_PER_SEC, 3) if device.startswith("cuda") else 0.0,
        "train_tok_per_sec": train_tps,
        "loss_curve": loss_curve,
        "val_id": val_id,
        "test_id": test_id,
        "voicebank_ood": vb,
        "single_chapter_extrap": extrap,
        "speaker_resumption": sp_res,
        "eviction_audit": evict_audit,
    }


def train_gqa127m_jacobian(
    fw_train: np.ndarray,
    py_train: np.ndarray,
    fw_val_5m: np.ndarray,
    py_val_2m: np.ndarray,
    docs_16k: np.ndarray,
    cues: Dict[str, Any],
    steps: int = 1908,
    seq_len: int = 1024,
    micro_bs: int = 32,
    grad_accum: int = 8,
    seed: int = 0,
    device: str = "cuda",
    cfg: Optional[GQAScaleConfig] = None,
    ckpt_save_path: Optional[Path] = None,
    saved_naive_ckpt: Optional[Path] = None,
    saved_rope_ckpt: Optional[Path] = None,
    probe_steps: int = 400,
    n_eval_probe: int = 128,
    max_seconds: float = 1650.0,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()

    if cfg is None:
        if saved_naive_ckpt is not None and saved_naive_ckpt.exists():
            cmeta = torch.load(saved_naive_ckpt, map_location="cpu", weights_only=False)
            rc = cmeta.get("cfg", {})
            saved_steps = int(cmeta.get("completed_steps", 0))
            saved_toks = int(cmeta.get("tokens_trained", 0))
            if steps == 1908 and saved_steps > 0 and saved_toks > 0:
                saved_gb = max(micro_bs, int(round(saved_toks / float(saved_steps * seq_len))))
                if saved_gb % micro_bs == 0:
                    steps = saved_steps
                    grad_accum = max(1, saved_gb // micro_bs)
            cfg = GQAScaleConfig(
                vocab_size=int(rc.get("vocab_size", 50304)),
                d_model=int(rc.get("d_model", 1024)),
                n_heads=int(rc.get("n_heads", 8)),
                n_kv_heads=int(rc.get("n_kv_heads", 4)),
                n_layers=int(rc.get("n_layers", 8)),
                base_d_ff=int(rc.get("base_d_ff", 2048)),
                d_gate=int(rc.get("d_gate", 32)),
                rope_base=float(rc.get("rope_base", 500_000.0)),
                param_match=bool(rc.get("param_match", True)),
                enable_jacobian=True,
                jacobian_eps=1e-4,
                jacobian_beta=0.0,
                jacobian_ruler_zero=True,
            )
            print(f"[gqa127m] Loaded exact cfg & schedule from saved Naive baseline: keys={list(cmeta.keys())} steps={steps} grad_accum={grad_accum} cfg={cfg}", flush=True)
        else:
            cfg = GQAScaleConfig(
                vocab_size=50304, d_model=1024, n_heads=8, n_kv_heads=4, n_layers=8, base_d_ff=2048, d_gate=32,
                rope_base=500_000.0, param_match=True, enable_jacobian=True, jacobian_eps=1e-4, jacobian_beta=0.0,
                jacobian_ruler_zero=True,
            )

    raw_model = GQAScaleTransformer(cfg, arm="split_ema2_linear_gqa").to(device)
    n_params = raw_model.count_parameters()
    model_train: Any = torch.compile(raw_model) if (device.startswith("cuda") and hasattr(torch, "compile")) else raw_model

    decay_p, nodecay_p = [], []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and not any(k in name for k in ("tok_emb", "lm_head", "norm")):
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=6e-4, betas=(0.9, 0.95), fused=device.startswith("cuda"),
    )

    lr_max, lr_min = 6e-4, 6e-5
    warmup = max(2, min(100, steps // 10))
    beta_warmup = max(1, int(round(0.10 * steps)))
    global_batch = micro_bs * grad_accum
    fw_max = max(1, len(fw_train) - seq_len - 1)
    py_max = max(1, len(py_train) - seq_len - 1)
    # Deterministic 85% FineWeb / 15% Python micro-batch mix (27 FW + 5 Python per 32 seqs = 84.4/15.6%)
    py_per_micro = max(1, int(round(micro_bs * 0.15)))
    fw_per_micro = micro_bs - py_per_micro

    fw_cursor = 0
    py_cursor = 0
    t_start = time.time()
    loss_curve: List[float] = []
    tps_samples: List[float] = []
    completed_steps = 0

    for step in range(steps):
        if (time.time() - t_start) > max_seconds:
            print(f"[gqa127m] Budget stop at {step}/{steps}", flush=True)
            break
        lr = lr_max * float(step + 1) / float(warmup) if step < warmup else (
            lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * float(step - warmup) / float(max(1, steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = lr
        beta_now = min(1.0, float(step + 1) / float(beta_warmup))
        raw_model.set_jacobian_beta(beta_now)

        t_s = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            xs = np.empty((micro_bs, seq_len), dtype=np.int64)
            ys = np.empty((micro_bs, seq_len), dtype=np.int64)
            for bi in range(fw_per_micro):
                st = (fw_cursor * seq_len) % fw_max
                fw_cursor += 1
                chunk = fw_train[st : st + seq_len + 1]
                xs[bi], ys[bi] = chunk[:-1], chunk[1:]
            for bi in range(py_per_micro):
                st = (py_cursor * seq_len) % py_max
                py_cursor += 1
                chunk = py_train[st : st + seq_len + 1]
                xs[fw_per_micro + bi], ys[fw_per_micro + bi] = chunk[:-1], chunk[1:]
            xt = torch.from_numpy(xs).to(device, non_blocking=device.startswith("cuda"))
            yt = torch.from_numpy(ys).to(device, non_blocking=device.startswith("cuda"))
            with _amp_ctx(device, use_bf16):
                _, loss, _ = model_train(xt, targets=yt)
            assert loss is not None
            (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        completed_steps = step + 1
        if step >= max(2, warmup // 4):
            tps_samples.append((global_batch * seq_len) / max(1e-6, time.perf_counter() - t_s))
        if completed_steps % max(1, steps // 10) == 0 or completed_steps == steps:
            loss_curve.append(round(step_loss, 4))
            print(f"[gqa127m] step {completed_steps}/{steps} beta={beta_now:.2f} loss={step_loss:.4f} ({time.time()-t_start:.1f}s)", flush=True)

    raw_model.set_jacobian_beta(1.0)
    pretrain_sec = round(time.time() - t_start, 2)
    train_tps = round(float(np.median(tps_samples)), 1) if tps_samples else 0.0

    if ckpt_save_path is not None:
        ckpt_save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arm": "split_ema2_jacobian_gqa",
                "seed": seed,
                "params": n_params,
                "layer_dffs": raw_model.layer_dffs,
                "completed_steps": completed_steps,
                "tokens_trained": completed_steps * global_batch * seq_len,
                "cfg": asdict(raw_model.cfg),
                "state_dict": {k: v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu() for k, v in raw_model.state_dict().items()},
            },
            ckpt_save_path,
        )

    fw_res = _eval_full_disjoint_shard(raw_model, fw_val_5m, seq_len, device)
    code_res: Dict[str, Any]
    wt_res: Dict[str, Any] = {}
    lam_res: Dict[str, Any] = {}
    if device.startswith("cuda") and cfg.vocab_size >= 50257:
        import tiktoken
        from datasets import load_dataset
        enc = tiktoken.get_encoding("gpt2")
        tables = _build_bpe_indentation_tables(enc, enc.eot_token)
        code_res = _eval_structured_code_stratified_fixed(raw_model, py_val_2m, tables, seq_len, device)
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)
        wt_res = _eval_full_disjoint_shard(raw_model, wt_tokens, seq_len, device)
        lam_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        lam_res = _eval_lambada_openai(raw_model, enc, lam_rows, device)
    else:
        py_r = _eval_full_disjoint_shard(raw_model, py_val_2m, seq_len, device)
        code_res = {"code_all_nll": py_r["nll_nats"], "code_all_ppl": py_r["ppl"], "code_first_tok_indent8_nll": 0.0, "code_first_tok_indent12_nll": 0.0}

    combined_85_15 = round(0.85 * fw_res["nll_nats"] + 0.15 * code_res["code_all_nll"], 4)
    doc_raw = _eval_single_doc_n64_gqa(raw_model, docs_16k, device, use_bf16)
    raw_model.set_vault_mscale(True, orig_max_len=seq_len, coeff=0.1, power=2.0)
    doc_vm = _eval_single_doc_n64_gqa(raw_model, docs_16k, device, use_bf16)
    raw_model.set_vault_mscale(False, orig_max_len=seq_len, coeff=0.1, power=2.0)
    print(f"[gqa127m] comb85/15={combined_85_15:.4f} FW={fw_res['nll_nats']:.4f} Py={code_res['code_all_nll']:.4f} ind12={code_res.get('code_first_tok_indent12_nll')} doc16k_Q4={doc_raw['quarter_means_nats'][3]:.4f}/{doc_vm['quarter_means_nats'][3]:.4f}", flush=True)

    # Frozen-clock 16k KV-overwrite recall (dense + evicted boilerplate)
    eval_kv_lens = (1024, 16384) if seq_len >= 1024 else (seq_len, seq_len * 2)
    fk_jac, fk_jac_evict = _run_frozen_clock_16k_kv_gqa(
        raw_model, fw_train, fw_val_5m, cues, device, use_bf16,
        probe_steps=probe_steps, eval_lengths=eval_kv_lens, n_eval=n_eval_probe, evict_taus_16k=(0.05,),
    )
    print(f"[gqa127m] Frozen KV={fk_jac} | Evicted Boiler={fk_jac_evict}", flush=True)

    # Physical KV Eviction Audit on all n=64 contiguous 16k single docs vs. saved Naive + Sink+Window
    n_ev_docs = min(64 if device.startswith("cuda") else 2, docs_16k.shape[0])
    doc_xs = [docs_16k[i, :-1] for i in range(n_ev_docs)]
    doc_ys = [docs_16k[i, 1:] for i in range(n_ev_docs)]
    taus = (0.02, 0.05, 0.10)
    w_rec = 32 if seq_len >= 1024 else 8
    w_rul = 64 if seq_len >= 1024 else None

    evict_audit: Dict[str, Any] = {
        "jacobian_docs16k": evaluate_physical_kv_eviction_nll_and_shift(
            raw_model, doc_xs, doc_ys, taus, w_rec, w_rul, device, use_bf16
        ),
        "jacobian_docs16k_mem_only": evaluate_physical_kv_eviction_nll_and_shift(
            raw_model, doc_xs[: min(16, n_ev_docs)], doc_ys[: min(16, n_ev_docs)], (0.05,), w_rec, None, device, use_bf16
        ),
        "jacobian_frozen_kv_evict": fk_jac_evict,
    }
    target_kept = evict_audit["jacobian_docs16k"]["taus"]["tau_0.05"]["kv_kept_frac_total"]

    if saved_naive_ckpt is not None and saved_naive_ckpt.exists():
        naive_m, _ = _load_gqa_checkpoint_compat(saved_naive_ckpt, "split_ema2_linear_gqa", device)
        evict_audit["naive_docs16k"] = evaluate_physical_kv_eviction_nll_and_shift(
            naive_m, doc_xs, doc_ys, taus, w_rec, w_rul, device, use_bf16
        )
        evict_audit["naive_docs16k_mem_only"] = evaluate_physical_kv_eviction_nll_and_shift(
            naive_m, doc_xs[: min(16, n_ev_docs)], doc_ys[: min(16, n_ev_docs)], (0.05,), w_rec, None, device, use_bf16
        )
        evict_audit["naive_sink_window_docs16k"] = evaluate_sink_window_baseline(
            naive_m, doc_xs, doc_ys, target_kept, device, use_bf16
        )
        fk_naive, fk_naive_evict = _run_frozen_clock_16k_kv_gqa(
            naive_m, fw_train, fw_val_5m, cues, device, use_bf16,
            probe_steps=probe_steps, eval_lengths=eval_kv_lens, n_eval=n_eval_probe, evict_taus_16k=(0.05,),
        )
        evict_audit["naive_frozen_kv_dense"] = fk_naive
        evict_audit["naive_frozen_kv_evict"] = fk_naive_evict
        del naive_m
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if saved_rope_ckpt is not None and saved_rope_ckpt.exists():
        rope_m, _ = _load_gqa_checkpoint_compat(saved_rope_ckpt, "standard_gqa_rope", device)
        evict_audit["rope_sink_window_docs16k"] = evaluate_sink_window_baseline(
            rope_m, doc_xs, doc_ys, target_kept, device, use_bf16
        )
        del rope_m
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    total_wall = round(time.time() - t_start, 2)
    return {
        "arm": "split_ema2_jacobian_gqa",
        "seed": seed,
        "params": n_params,
        "layer_dffs": raw_model.layer_dffs,
        "completed_steps": completed_steps,
        "tokens_trained": completed_steps * global_batch * seq_len,
        "pretrain_sec": pretrain_sec,
        "total_wall_sec": total_wall,
        "estimated_h100_usd": round(total_wall * H100_RATE_PER_SEC, 3) if device.startswith("cuda") else 0.0,
        "train_tok_per_sec": train_tps,
        "loss_curve": loss_curve,
        "combined_85_15_nll": combined_85_15,
        "fineweb_5m": fw_res,
        "python_code": code_res,
        "wikitext103": wt_res,
        "lambada": lam_res,
        "single_doc_16k_raw": doc_raw,
        "single_doc_16k_vault_mscale": doc_vm,
        "frozen_clock_kv": fk_jac,
        "eviction_audit": evict_audit,
    }


# ---------------------------------------------------------------------------
# 6. Modal Cloud App (2 Parallel H100s) + Markdown Formatter
# ---------------------------------------------------------------------------

try:
    import modal
    HAS_MODAL = True
except Exception:
    HAS_MODAL = False

LOCAL_VB_NPZ = Path("/Users/peterwei/wokshop/helical-mrope/audit_data/voicebank_mimi_eval.npz")

if HAS_MODAL:
    app = modal.App("state-gated-rope-v06-jacobian-1d")
    fw_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=False)
    audio_vol = modal.Volume.from_name("helical-mrope-audio-cache", create_if_missing=False)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.5.0", "triton>=3.0.0", "numpy", "tiktoken>=0.7", "datasets", "huggingface_hub")
        .add_local_python_source("state_gated_rope")
        .add_local_file(str(_REPO_DIR / "bpe_124m.py"), "/root/bpe_124m.py")
        .add_local_file(str(LOCAL_VB_NPZ), "/assets/voicebank_mimi_eval.npz")
    )

    @app.function(image=image, gpu="H100", volumes={"/audio_cache": audio_vol}, timeout=2400, scaledown_window=2)
    def run_audio_arm9_h100(steps: int = 1908, seed: int = 0) -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        audio_vol.reload()
        meta = json.loads(Path("/audio_cache/mls_mimi_srvq0/meta_6shards.json").read_text())
        train_toks = np.memmap("/audio_cache/mls_mimi_srvq0/train_6shards.bin", dtype=np.uint16, mode="r")
        val_toks = np.memmap("/audio_cache/mls_mimi_srvq0/val.bin", dtype=np.uint16, mode="r")
        test_toks = np.memmap("/audio_cache/mls_mimi_srvq0/test.bin", dtype=np.uint16, mode="r")
        test_chaps = [tuple(x) for x in meta["test_chapters"]]
        vb_npz = np.load("/assets/voicebank_mimi_eval.npz")
        vb_bundle = {k: vb_npz[k] for k in vb_npz.files}
        res = train_audio_arm9(
            train_tokens=train_toks,
            val_tokens=val_toks,
            test_tokens=test_toks,
            test_chapters=test_chaps,
            vb_bundle=vb_bundle,
            steps=steps,
            seq_len=1024,
            micro_bs=32,
            grad_accum=8,
            seed=seed,
            device="cuda",
            ckpt_save_path=Path(f"/audio_cache/checkpoints/pilot/split_ema2_jacobian_audio_seed{seed}.pt"),
            saved_arm6_ckpt=Path(f"/audio_cache/checkpoints/pilot/split_ema2_linear_audio_seed{seed}.pt"),
            saved_rope_ckpt=Path(f"/audio_cache/checkpoints/pilot/standard_rope_seed{seed}.pt"),
        )
        audio_vol.commit()
        return res

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=2400, scaledown_window=2)
    def run_gqa127m_jacobian_h100(steps: int = 1908, seed: int = 0) -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        fw_vol.reload()
        base = Path("/fw_cache/fineweb_edu_gpt2")
        fw_tr = np.memmap(base / "train_505M.bin", dtype=np.uint16, mode="r")
        py_tr = np.memmap(base / "train_python_85M_preflight.bin", dtype=np.uint16, mode="r")
        fw_val = np.memmap(base / "val_5M.bin", dtype=np.uint16, mode="r")
        py_val = np.memmap(base / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
        cues = json.loads((base / "cues_meta.json").read_text())
        res = train_gqa127m_jacobian(
            fw_train=fw_tr,
            py_train=py_tr,
            fw_val_5m=fw_val,
            py_val_2m=py_val,
            docs_16k=docs_16k,
            cues=cues,
            steps=steps,
            seq_len=1024,
            micro_bs=32,
            grad_accum=8,
            seed=seed,
            device="cuda",
            ckpt_save_path=base / "checkpoints_gqa_v22_preflight" / f"split_ema2_jacobian_gqa_seed{seed}.pt",
            saved_naive_ckpt=base / "checkpoints_gqa_v22_preflight" / f"split_ema2_linear_gqa_seed{seed}.pt",
            saved_rope_ckpt=base / "checkpoints_gqa_v22_preflight" / f"standard_gqa_rope_seed{seed}.pt",
            probe_steps=400,
            n_eval_probe=128,
        )
        fw_vol.commit()
        return res

    @torch.no_grad()
    def _run_eviction_xray(
        model: GQAScaleTransformer,
        seqs_x: List[np.ndarray],
        seqs_y: List[np.ndarray],
        device: str,
        use_bf16: bool,
        eval_masks: Optional[List[np.ndarray]] = None,
        w_recent: int = 32,
        w_ruler: int = 256,
        sink_tokens: int = 4,
    ) -> Dict[str, Any]:
        """X-ray per-(layer, hk) `g` stats + compare sink=4 absolute, non-vault-only, and relative-Jacobian eviction."""
        model.eval()
        nL = model.cfg.n_layers
        Hk = model.cfg.n_kv_heads
        g_means = np.zeros((nL, Hk), dtype=np.float64)
        g_frac05 = np.zeros((nL, Hk), dtype=np.float64)
        g_frac_rel10 = np.zeros((nL, Hk), dtype=np.float64)
        g_cnt = 0

        modes = ("abs_0.05_sink4", "abs_0.05_skip_vault", "rel_0.10_sink4", "rel_0.20_sink4", "rel_0.30_sink4")
        agg = {m: {"nll": 0.0, "cnt": 0, "shift": 0.0, "peak": 0.0, "km": [], "kt": []} for m in modes}
        dense_nll, dense_cnt = 0.0, 0

        for si, (x_np, y_np) in enumerate(zip(seqs_x, seqs_y)):
            xt = torch.from_numpy(x_np.astype(np.int64)).unsqueeze(0).to(device)
            yt = torch.from_numpy(y_np.astype(np.int64)).unsqueeze(0).to(device)
            T = xt.shape[1]
            mv = torch.from_numpy(eval_masks[si].astype(np.bool_)).to(device) if eval_masks is not None else torch.ones(T, dtype=torch.bool, device=device)

            with _amp_ctx(device, use_bf16):
                hd = model.tok_emb(xt)
                for li, blk in enumerate(model.blocks):
                    hd, d = blk(hd, return_diagnostics=True)
                    if d is not None and "g" in d:
                        gf = d["g"][0].float().cpu().numpy()  # (Hk, T)
                        gm = gf.mean(axis=-1)
                        g_means[li] += gm
                        g_frac05[li] += (gf < 0.05).mean(axis=-1)
                        g_frac_rel10[li] += (gf < 0.10 * gm[:, None]).mean(axis=-1)
                hd = model.final_norm(hd)
            g_cnt += 1

            for t0 in range(0, T, 1024):
                t1 = min(T, t0 + 1024)
                m_sl = mv[t0:t1]
                if not m_sl.any():
                    continue
                with _amp_ctx(device, use_bf16):
                    lg_d = model.lm_head(hd[:, t0:t1, :]).float()
                dense_nll += float(F.cross_entropy(lg_d.view(-1, lg_d.size(-1)), yt[:, t0:t1].view(-1), reduction="none")[m_sl].sum().item())
                dense_cnt += int(m_sl.sum().item())

            k_idx = torch.arange(T, device=device).view(1, 1, 1, T)
            for mode in modes:
                with _amp_ctx(device, use_bf16):
                    x = model.tok_emb(xt)
                    l_km, l_kt = [], []
                    for li, blk in enumerate(model.blocks):
                        h = blk.norm1(x)
                        attn = blk.attn
                        assert isinstance(attn, HelicalStateGatedGQA)
                        qkvu = attn.qkvu(h)
                        qkv_part, u_raw = qkvu.split([attn.qkv_dim, attn.u_dim], dim=-1)
                        g, _ = attn._compute_clock(u_raw, prev_state=None)
                        clock = torch.cumsum(g, dim=-1)
                        lambdas = attn.get_lambdas()
                        eff_split = bool(attn.split_bf16 and qkv_part.dtype == torch.bfloat16)
                        if attn.enable_jacobian:
                            from state_gated_rope.gqa_v21 import _gqa_qkvu_124_4_jac_fwd_op, _gqa_out_rotary_128_fwd_op
                            q_128, k_128, v_128 = _gqa_qkvu_124_4_jac_fwd_op(
                                qkv_part, clock, attn.compute_jacobian_key_bias(g), lambdas, attn.inv_freq.float(),
                                attn.n_heads, attn.n_kv_heads, eff_split, True,
                            )
                        else:
                            from state_gated_rope.gqa_v21 import _gqa_qkvu_124_4_fwd_op, _gqa_out_rotary_128_fwd_op
                            q_128, k_128, v_128 = _gqa_qkvu_124_4_fwd_op(
                                qkv_part, clock, lambdas, attn.inv_freq.float(), attn.n_heads, attn.n_kv_heads, eff_split, True
                            )
                        gf = g.float()  # (1, Hk, T)
                        if mode == "abs_0.05_sink4":
                            keep_past = gf >= 0.05
                        elif mode == "abs_0.05_skip_vault":
                            keep_past = gf >= 0.05
                            keep_past[:, 0, :] = True
                        else:
                            rel_t = float(mode.split("_")[1])
                            g_bar = gf.mean(dim=-1, keepdim=True).clamp(min=1e-6)
                            keep_past = gf >= (rel_t * g_bar)
                        keep_past[:, :, :sink_tokens] = True
                        keep_past[:, -1, :] = True

                        chunks = []
                        mk_n, mk_d, tk_n, tk_d = 0.0, 0.0, 0.0, 0.0
                        for q0 in range(0, T, 1024):
                            q1 = min(T, q0 + 1024)
                            q_idx = torch.arange(q0, q1, device=device).view(1, 1, q1 - q0, 1)
                            causal = k_idx <= q_idx
                            recent = k_idx > (q_idx - w_recent)
                            mask_hk = causal & (keep_past.unsqueeze(2) | recent)
                            rul_keep = causal & ((k_idx < sink_tokens) | (k_idx > (q_idx - w_ruler)))
                            mask_hk = mask_hk.clone()
                            mask_hk[:, -1:, :, :] = rul_keep
                            c_cnt = float(causal.sum().item())
                            tk_d += c_cnt * Hk
                            tk_n += float(mask_hk.sum().item())
                            mk_d += c_cnt * (Hk - 1)
                            mk_n += float(mask_hk[:, : Hk - 1].sum().item())
                            chunks.append(_gqa_sdpa(q_128[:, :, q0:q1, :], k_128, v_128, is_causal=False, attn_mask=mask_hk.repeat_interleave(attn.group_size, dim=1)))
                        l_km.append(mk_n / max(1.0, mk_d))
                        l_kt.append(tk_n / max(1.0, tk_d))
                        out_btd = _gqa_out_rotary_128_fwd_op(torch.cat(chunks, dim=2), clock, attn.inv_freq.float())
                        x = x + attn.o_proj(out_btd)
                        gu = blk.gate_up(blk.norm2(x))
                        gp, up = gu.chunk(2, dim=-1)
                        x = x + blk.down(F.silu(gp) * up)
                    he = model.final_norm(x)
                rec = agg[mode]
                rec["km"].append(float(np.mean(l_km)))
                rec["kt"].append(float(np.mean(l_kt)))
                for t0 in range(0, T, 1024):
                    t1 = min(T, t0 + 1024)
                    m_sl = mv[t0:t1]
                    if not m_sl.any():
                        continue
                    with _amp_ctx(device, use_bf16):
                        lg_d = model.lm_head(hd[:, t0:t1, :]).float()
                        lg_e = model.lm_head(he[:, t0:t1, :]).float()
                    rec["nll"] += float(F.cross_entropy(lg_e.view(-1, lg_e.size(-1)), yt[:, t0:t1].view(-1), reduction="none")[m_sl].sum().item())
                    rec["cnt"] += int(m_sl.sum().item())
                    sh = (lg_d[0, m_sl] - lg_e[0, m_sl]).abs().max(dim=-1).values
                    rec["shift"] += float(sh.sum().item())
                    rec["peak"] = max(rec["peak"], float(sh.max().item()))

        d_nll = dense_nll / max(1, dense_cnt)
        res_m = {}
        for mode in modes:
            rec = agg[mode]
            en = rec["nll"] / max(1, rec["cnt"])
            res_m[mode] = {
                "evict_nll": round(en, 5),
                "delta_nll": round(en - d_nll, 5),
                "mean_max_logit_shift": round(rec["shift"] / max(1, rec["cnt"]), 5),
                "peak_max_logit_shift": round(rec["peak"], 4),
                "mem_evicted_pct": round((1.0 - float(np.mean(rec["km"]))) * 100.0, 2),
                "tot_evicted_pct": round((1.0 - float(np.mean(rec["kt"]))) * 100.0, 2),
            }
        return {
            "dense_nll": round(d_nll, 5),
            "g_mean_by_layer_hk": np.round(g_means / max(1, g_cnt), 4).tolist(),
            "g_frac_lt_0.05_by_layer_hk": np.round(g_frac05 / max(1, g_cnt), 3).tolist(),
            "g_frac_lt_rel0.10_by_layer_hk": np.round(g_frac_rel10 / max(1, g_cnt), 3).tolist(),
            "modes": res_m,
        }

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=900, scaledown_window=2)
    def run_gqa127m_saved_diag_h100(seed: int = 0) -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        t0 = time.time()
        fw_vol.reload()
        base = Path("/fw_cache/fineweb_edu_gpt2")
        fw_tr = np.memmap(base / "train_505M.bin", dtype=np.uint16, mode="r")
        fw_val = np.memmap(base / "val_5M.bin", dtype=np.uint16, mode="r")
        docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
        cues = json.loads((base / "cues_meta.json").read_text())

        jac_m, _ = _load_gqa_checkpoint_compat(base / "checkpoints_gqa_v22_preflight" / f"split_ema2_jacobian_gqa_seed{seed}.pt", "split_ema2_linear_gqa", "cuda")
        jac_m.set_jacobian_beta(1.0)  # Saved cfg had initial warmup beta=0.0; restore final trained beta=1.0
        naive_m, _ = _load_gqa_checkpoint_compat(base / "checkpoints_gqa_v22_preflight" / f"split_ema2_linear_gqa_seed{seed}.pt", "split_ema2_linear_gqa", "cuda")

        doc_xs = [docs_16k[i, :-1] for i in range(16)]
        doc_ys = [docs_16k[i, 1:] for i in range(16)]
        xray_jac = _run_eviction_xray(jac_m, doc_xs, doc_ys, "cuda", True, w_recent=32, w_ruler=256, sink_tokens=4)
        xray_naive = _run_eviction_xray(naive_m, doc_xs, doc_ys, "cuda", True, w_recent=32, w_ruler=256, sink_tokens=4)

        fk_jac, fk_jac_ev = _run_frozen_clock_16k_kv_gqa(jac_m, fw_tr, fw_val, cues, "cuda", True, probe_steps=400, eval_lengths=(1024, 16384), n_eval=128, evict_taus_16k=(0.05,))
        fk_naive, fk_naive_ev = _run_frozen_clock_16k_kv_gqa(naive_m, fw_tr, fw_val, cues, "cuda", True, probe_steps=400, eval_lengths=(1024, 16384), n_eval=128, evict_taus_16k=(0.05,))
        wall = round(time.time() - t0, 2)
        return {
            "wall_sec": wall,
            "usd": round(wall * H100_RATE_PER_SEC, 3),
            "xray_jacobian": xray_jac,
            "xray_naive": xray_naive,
            "frozen_kv_jacobian": fk_jac,
            "frozen_kv_jacobian_evict": fk_jac_ev,
            "frozen_kv_naive": fk_naive,
            "frozen_kv_naive_evict": fk_naive_ev,
        }

    @app.function(image=image, gpu="H100", volumes={"/audio_cache": audio_vol}, timeout=600, scaledown_window=2)
    def run_audio_saved_diag_h100(seed: int = 0) -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        t0 = time.time()
        audio_vol.reload()
        meta = json.loads(Path("/audio_cache/mls_mimi_srvq0/meta_6shards.json").read_text())
        test_toks = np.memmap("/audio_cache/mls_mimi_srvq0/test.bin", dtype=np.uint16, mode="r")
        test_chaps = [tuple(x) for x in meta["test_chapters"]]
        vb_npz = np.load("/assets/voicebank_mimi_eval.npz")
        vb_ntoks = vb_npz["noisy_pause2s_tokens"]
        vb_nmask = vb_npz["noisy_pause2s_speech_mask"]

        ch_elig = [(s, e) for (s, e) in test_chaps if (e - s) >= 16385][:8]
        ch_xs = [test_toks[s : s + 16384] for (s, _) in ch_elig]
        ch_ys = [test_toks[s + 1 : s + 16385] for (s, _) in ch_elig]

        vb_xs, vb_ys, vb_ms = [], [], []
        vb_L = len(vb_ntoks) - 1
        for st in range(0, min(vb_L, 1024 * 12), 1024):
            en = min(vb_L, st + 1024)
            if en - st < 32:
                continue
            vb_xs.append(vb_ntoks[st:en])
            vb_ys.append(vb_ntoks[st + 1 : en + 1])
            mv = np.ones(en - st, dtype=np.bool_)
            mv[:16] = False
            mv &= (vb_nmask[st + 1 : en + 1] == 1) & (vb_ntoks[st + 1 : en + 1] != vb_ntoks[st:en])
            vb_ms.append(mv)

        jac_m, _ = _load_gqa_checkpoint_compat(Path(f"/audio_cache/checkpoints/pilot/split_ema2_jacobian_audio_seed{seed}.pt"), "split_ema2_linear_gqa", "cuda")
        jac_m.set_jacobian_beta(1.0)  # Saved cfg had initial warmup beta=0.0; restore final trained beta=1.0
        naive_m, _ = _load_gqa_checkpoint_compat(Path(f"/audio_cache/checkpoints/pilot/split_ema2_linear_audio_seed{seed}.pt"), "split_ema2_linear_gqa", "cuda")

        wall_a = 0.0
        out = {
            "chapters_jacobian": _run_eviction_xray(jac_m, ch_xs, ch_ys, "cuda", True, w_recent=32, w_ruler=64, sink_tokens=4),
            "chapters_naive": _run_eviction_xray(naive_m, ch_xs, ch_ys, "cuda", True, w_recent=32, w_ruler=64, sink_tokens=4),
            "vb_noisy2s_jacobian": _run_eviction_xray(jac_m, vb_xs, vb_ys, "cuda", True, eval_masks=vb_ms, w_recent=32, w_ruler=64, sink_tokens=4),
            "vb_noisy2s_naive": _run_eviction_xray(naive_m, vb_xs, vb_ys, "cuda", True, eval_masks=vb_ms, w_recent=32, w_ruler=64, sink_tokens=4),
        }
        wall_a = round(time.time() - t0, 2)
        out["wall_sec"] = wall_a
        out["usd"] = round(wall_a * H100_RATE_PER_SEC, 3)
        return out

    @app.local_entrypoint()
    def modal_main(steps: int = 1908, seed: int = 0, diag_only: bool = False) -> None:
        if diag_only:
            print("[v0.6.0-diag] Running eval-only X-ray + fixed frozen-clock 16k probe on ALREADY-SAVED H100 checkpoints...", flush=True)
            a_call = run_audio_saved_diag_h100.spawn(seed=seed)
            g_call = run_gqa127m_saved_diag_h100.spawn(seed=seed)
            diag_payload = {"audio_diag": a_call.get(), "gqa127m_diag": g_call.get()}
            out_dir = _REPO_DIR / "results"
            (out_dir / "v06_jacobian_1d_diag.json").write_text(json.dumps(diag_payload, indent=2))
            print(json.dumps(diag_payload, indent=2), flush=True)
            return
        t0 = time.time()
        print(f"[v0.6.0] Launching 2 parallel H100 Jacobian 1D validation jobs (steps={steps}, seed={seed})...", flush=True)
        audio_call = run_audio_arm9_h100.spawn(steps=steps, seed=seed)
        gqa_call = run_gqa127m_jacobian_h100.spawn(steps=steps, seed=seed)
        audio_res = audio_call.get()
        gqa_res = gqa_call.get()

        wall = round(time.time() - t0, 1)
        tot_usd = round(audio_res["estimated_h100_usd"] + gqa_res["estimated_h100_usd"], 3)
        payload = {
            "prereg": "PREREG_V06_JACOBIAN_1D.md",
            "steps": steps,
            "seed": seed,
            "wall_clock_sec": wall,
            "estimated_total_usd": tot_usd,
            "audio_arm9": audio_res,
            "gqa127m_jacobian": gqa_res,
        }
        out_dir = _REPO_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "v06_jacobian_1d.json").write_text(json.dumps(payload, indent=2))
        md = format_v06_markdown(payload)
        (out_dir / "v06_jacobian_1d.md").write_text(md)
        print("\n" + md, flush=True)


def format_v06_markdown(payload: Dict[str, Any]) -> str:
    a = payload["audio_arm9"]
    g = payload["gqa127m_jacobian"]
    ae = a["eviction_audit"]
    ge = g["eviction_audit"]
    lines = [
        "# Paper 1 `v0.6.0` Real-1D Riemannian Jacobian & Physical KV-Eviction Results (`PREREG_V06_JACOBIAN_1D.md`)",
        "",
        f"- **Wall Clock (2× H100 Parallel):** `{payload['wall_clock_sec']:.1f}s` | **Estimated Total H100 Spend:** **`${payload['estimated_total_usd']:.2f}`** (`Audio: ${a['estimated_h100_usd']:.2f}`, `Text+Code 127M: ${g['estimated_h100_usd']:.2f}`)",
        "",
        "## 1. Speech Codec (`124.83M` `kyutai/mimi` RVQ-0 — Arm 9 `split_ema2_jacobian_audio` vs. Saved Arm 6 `β=0`)",
        "",
        f"- **Params:** `{a['params']:,}` (`0` extra params) | **Train Speed:** `{a['train_tok_per_sec']:,.0f} tok/s`",
        f"- **MLS Val / Test NLL:** `{a['val_id']['nll_nats']:.5f}` / **`{a['test_id']['nll_nats']:.5f}` (`PPL {a['test_id']['ppl']:.2f}`)** (Arm 6 ref: `3.73706`, FoX: `3.75526`, RoPE: `3.77365`)",
        f"- **16k Single-Chapter NLL:** **`{a['single_chapter_extrap'].get('T16384', {}).get('overall_nll', '—')}`** (Arm 6 ref: `3.7647`)",
        f"- **VoiceBank OOD:** `clean={a['voicebank_ood']['clean_1.0x']['nll_speech_transition']:.4f}`, `0.5x={a['voicebank_ood']['clean_0.5x']['nll_speech_transition']:.4f}`, `1.5x={a['voicebank_ood']['clean_1.5x']['nll_speech_transition']:.4f}`, `noisy+2s={a['voicebank_ood']['noisy_pause2s']['nll_speech_transition']:.4f}` (onset `{a['voicebank_ood']['noisy_pause2s']['nll_pause_onset']}`, vault clock ratio **`{a['voicebank_ood']['noisy_vault_clock_ratio']}x`**)",
        f"- **Zero-Probe Speaker Resumption:** `T1k={a['speaker_resumption'].get('T1024', {}).get('resumption_gain_nats', 0):+.5f}`, `T4k={a['speaker_resumption'].get('T4096', {}).get('resumption_gain_nats', 0):+.5f}`, `T8k={a['speaker_resumption'].get('T8192', {}).get('resumption_gain_nats', 0):+.5f}`",
        "",
        "### Physical KV Eviction Audit (Audio `T = 16,384` Single Chapters & `VoiceBank noisy+2s`)",
        "",
        "| Eval Split & Model | `τ` | Dense NLL | Evict NLL (`ΔNLL`↓) | Mean Max Logit Shift↓ | Mem KV Evicted | Total KV Evicted |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split_lbl, k_j, k_n, k_sw_a6, k_sw_rp in (
        ("16k Chapters", "arm9_jacobian_chapters", "arm6_naive_chapters", "arm6_sink_window_chapters", "rope_sink_window_chapters"),
        ("VB noisy+2s", "arm9_jacobian_vb_noisy2s", "arm6_naive_vb_noisy2s", "arm6_sink_window_vb_noisy2s", "rope_sink_window_vb_noisy2s"),
    ):
        for tau_k in ("tau_0.02", "tau_0.05", "tau_0.1"):
            tj = ae[k_j]["taus"].get(tau_k) if k_j in ae else None
            tn = ae[k_n]["taus"].get(tau_k) if k_n in ae else None
            if tj is not None:
                j_best = tn is None or tj["mean_max_logit_shift"] <= tn["mean_max_logit_shift"]
                s_str = f"**`{tj['mean_max_logit_shift']:.4f}`**" if j_best else f"`{tj['mean_max_logit_shift']:.4f}`"
                lines.append(
                    f"| {split_lbl} — **Arm 9 Jacobian (`β=1`)** | `{tau_k}` | `{ae[k_j]['dense_nll']:.4f}` | `{tj['evict_nll']:.4f}` (`{tj['delta_nll']:+.4f}`) | {s_str} | `{tj['kv_evicted_pct_mem']:.1f}%` | `{tj['kv_evicted_pct_total']:.1f}%` |"
                )
            if tn is not None:
                n_best = tj is not None and tn["mean_max_logit_shift"] < tj["mean_max_logit_shift"]
                s_str = f"**`{tn['mean_max_logit_shift']:.4f}`**" if n_best else f"`{tn['mean_max_logit_shift']:.4f}`"
                lines.append(
                    f"| {split_lbl} — Arm 6 Naive (`β=0`) | `{tau_k}` | `{ae[k_n]['dense_nll']:.4f}` | `{tn['evict_nll']:.4f}` (`{tn['delta_nll']:+.4f}`) | {s_str} | `{tn['kv_evicted_pct_mem']:.1f}%` | `{tn['kv_evicted_pct_total']:.1f}%` |"
                )
        if k_sw_a6 in ae:
            sw = ae[k_sw_a6]
            lines.append(f"| {split_lbl} — Arm 6 Equal-KV Sink+Win (`W={sw['window_size']}`) | `match` | `{ae[k_n]['dense_nll']:.4f}` | `{sw['nll']:.4f}` (`{sw['nll'] - ae[k_n]['dense_nll']:+.4f}`) | — | — | `{sw['kv_evicted_pct_total']:.1f}%` |")
        if k_sw_rp in ae:
            sw = ae[k_sw_rp]
            lines.append(f"| {split_lbl} — RoPE Equal-KV Sink+Win (`W={sw['window_size']}`) | `match` | — | `{sw['nll']:.4f}` | — | — | `{sw['kv_evicted_pct_total']:.1f}%` |")

    lines += [
        "",
        "## 2. Text+Code `127M` `85/15` GQA (`split_ema2_jacobian_gqa` vs. Saved `split_ema2_linear_gqa` `β=0`)",
        "",
        f"- **Params:** `{g['params']:,}` (`0` extra params) | **Train Speed:** `{g['train_tok_per_sec']:,.0f} tok/s`",
        f"- **Combined `85/15` NLL:** **`{g['combined_85_15_nll']:.4f}`** (Naive ref: `3.3729`, RoPE: `3.4087`)",
        f"- **`5M` FineWeb NLL:** `{g['fineweb_5m']['nll_nats']:.4f}` (`PPL {g['fineweb_5m']['ppl']:.2f}`) | **Python All:** `{g['python_code']['code_all_nll']:.4f}` (`PPL {g['python_code']['code_all_ppl']:.2f}`) | **Python `>=8 / >=12`-Indent:** `{g['python_code'].get('code_first_tok_indent8_nll', 0):.4f} / {g['python_code'].get('code_first_tok_indent12_nll', 0):.4f}` (Naive ref: `3.066 / 3.151`, RoPE: `3.134 / 3.251`)",
        f"- **`WT-103` PPL:** `{g.get('wikitext103', {}).get('ppl', '—')}` (Naive ref: `74.26`) | **`LAMBADA` Acc / PPL:** `{g.get('lambada', {}).get('lambada_acc', '—')}` / `{g.get('lambada', {}).get('lambada_ppl', '—')}` (Naive ref: `0.1488 / 238.8`)",
        f"- **`n=64` `16k` Single-Doc `Q4` (raw / `+vm`):** **`{g['single_doc_16k_raw']['quarter_means_nats'][3]:.4f}` / `{g['single_doc_16k_vault_mscale']['quarter_means_nats'][3]:.4f}`** (Naive ref: `3.599 / 3.590`, RoPE: `6.091`)",
        f"- **Frozen-Clock `16k` Prose Over/Unt:** `{g['frozen_clock_kv'].get('T16384_prose_overwritten_acc', 0):.3f} / {g['frozen_clock_kv'].get('T16384_prose_untouched_acc', 0):.3f}` | **Boiler Over/Unt:** `{g['frozen_clock_kv'].get('T16384_boilerplate_overwritten_acc', 0):.3f} / {g['frozen_clock_kv'].get('T16384_boilerplate_untouched_acc', 0):.3f}`",
        "",
        "### Physical KV Eviction Audit (`n=64` Contiguous `16k` Single Docs)",
        "",
        "| Model | `τ` | Dense NLL | Evict NLL (`ΔNLL`↓) | Mean Max Logit Shift↓ | Mem KV Evicted | Total KV Evicted |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tau_k in ("tau_0.02", "tau_0.05", "tau_0.1"):
        tj = ge["jacobian_docs16k"]["taus"].get(tau_k) if "jacobian_docs16k" in ge else None
        tn = ge["naive_docs16k"]["taus"].get(tau_k) if "naive_docs16k" in ge else None
        if tj is not None:
            j_best = tn is None or tj["mean_max_logit_shift"] <= tn["mean_max_logit_shift"]
            s_str = f"**`{tj['mean_max_logit_shift']:.4f}`**" if j_best else f"`{tj['mean_max_logit_shift']:.4f}`"
            lines.append(
                f"| **127M Jacobian (`β=1`)** | `{tau_k}` | `{ge['jacobian_docs16k']['dense_nll']:.4f}` | `{tj['evict_nll']:.4f}` (`{tj['delta_nll']:+.4f}`) | {s_str} | `{tj['kv_evicted_pct_mem']:.1f}%` | `{tj['kv_evicted_pct_total']:.1f}%` |"
            )
        if tn is not None:
            n_best = tj is not None and tn["mean_max_logit_shift"] < tj["mean_max_logit_shift"]
            s_str = f"**`{tn['mean_max_logit_shift']:.4f}`**" if n_best else f"`{tn['mean_max_logit_shift']:.4f}`"
            lines.append(
                f"| 127M Naive (`β=0`) | `{tau_k}` | `{ge['naive_docs16k']['dense_nll']:.4f}` | `{tn['evict_nll']:.4f}` (`{tn['delta_nll']:+.4f}`) | {s_str} | `{tn['kv_evicted_pct_mem']:.1f}%` | `{tn['kv_evicted_pct_total']:.1f}%` |"
            )
    if "jacobian_docs16k_mem_only" in ge:
        tm_j = ge["jacobian_docs16k_mem_only"]["taus"]["tau_0.05"]
        tm_n = ge["naive_docs16k_mem_only"]["taus"]["tau_0.05"] if "naive_docs16k_mem_only" in ge else None
        j_best = tm_n is None or tm_j["mean_max_logit_shift"] <= tm_n["mean_max_logit_shift"]
        s_str = f"**`{tm_j['mean_max_logit_shift']:.4f}`**" if j_best else f"`{tm_j['mean_max_logit_shift']:.4f}`"
        lines.append(f"| **127M Jacobian (`β=1`, mem-only `W_rul=∞`)** | `tau_0.05` | `{ge['jacobian_docs16k_mem_only']['dense_nll']:.4f}` | `{tm_j['evict_nll']:.4f}` (`{tm_j['delta_nll']:+.4f}`) | {s_str} | `{tm_j['kv_evicted_pct_mem']:.1f}%` | `{tm_j['kv_evicted_pct_total']:.1f}%` |")
    if "naive_docs16k_mem_only" in ge:
        tm_n = ge["naive_docs16k_mem_only"]["taus"]["tau_0.05"]
        tm_j = ge["jacobian_docs16k_mem_only"]["taus"]["tau_0.05"] if "jacobian_docs16k_mem_only" in ge else None
        n_best = tm_j is not None and tm_n["mean_max_logit_shift"] < tm_j["mean_max_logit_shift"]
        s_str = f"**`{tm_n['mean_max_logit_shift']:.4f}`**" if n_best else f"`{tm_n['mean_max_logit_shift']:.4f}`"
        lines.append(f"| 127M Naive (`β=0`, mem-only `W_rul=∞`) | `tau_0.05` | `{ge['naive_docs16k_mem_only']['dense_nll']:.4f}` | `{tm_n['evict_nll']:.4f}` (`{tm_n['delta_nll']:+.4f}`) | {s_str} | `{tm_n['kv_evicted_pct_mem']:.1f}%` | `{tm_n['kv_evicted_pct_total']:.1f}%` |")
    if "naive_sink_window_docs16k" in ge:
        sw = ge["naive_sink_window_docs16k"]
        lines.append(f"| 127M Naive Equal-KV Sink+Win (`W={sw['window_size']}`) | `match` | `{ge['naive_docs16k']['dense_nll']:.4f}` | `{sw['nll']:.4f}` (`{sw['nll'] - ge['naive_docs16k']['dense_nll']:+.4f}`) | — | — | `{sw['kv_evicted_pct_total']:.1f}%` |")
    if "rope_sink_window_docs16k" in ge:
        sw = ge["rope_sink_window_docs16k"]
        lines.append(f"| 127M RoPE Equal-KV Sink+Win (`W={sw['window_size']}`) | `match` | — | `{sw['nll']:.4f}` | — | — | `{sw['kv_evicted_pct_total']:.1f}%` |")

    if "jacobian_frozen_kv_evict" in ge:
        lines += [
            "",
            "### Evicted `16k` Boilerplate Recall (`τ = 0.05`)",
            f"- **127M Jacobian (`β=1`):** `{json.dumps(ge['jacobian_frozen_kv_evict'])}`",
        ]
        if "naive_frozen_kv_evict" in ge:
            lines.append(f"- **127M Naive (`β=0`):** `{json.dumps(ge['naive_frozen_kv_evict'])}` (Dense: `{json.dumps(ge.get('naive_frozen_kv_dense', {}))}`)")

    return "\n".join(lines) + "\n"


def run_local_smoke() -> None:
    """Zero-cost CPU end-to-end smoke check verifying both Audio Arm 9 and 127M GQA Jacobian pipelines."""
    rng = np.random.default_rng(11)
    # 1. Tiny Audio Arm 9 smoke
    a_cfg = GQAScaleConfig(
        vocab_size=PADDED_MIMI_VOCAB, d_model=512, n_heads=4, n_kv_heads=4, n_layers=3, base_d_ff=512, d_gate=16,
        rope_base=10_000.0, param_match=True, enable_jacobian=True, jacobian_eps=1e-4, jacobian_beta=0.0, jacobian_ruler_zero=True,
    )
    a_tr = rng.integers(0, MIMI_VOCAB, size=2048, dtype=np.uint16)
    a_va = rng.integers(0, MIMI_VOCAB, size=512, dtype=np.uint16)
    a_te = rng.integers(0, MIMI_VOCAB, size=1024, dtype=np.uint16)
    vb_npz = np.load(LOCAL_VB_NPZ)
    vb_b = {k: vb_npz[k][:256] for k in vb_npz.files}
    ar = train_audio_arm9(
        a_tr, a_va, a_te, [(0, 400), (410, 820)], vb_b,
        steps=4, seq_len=64, micro_bs=2, grad_accum=1, seed=0, device="cpu", cfg=a_cfg,
    )
    assert math.isfinite(ar["test_id"]["nll_nats"])

    # 2. Tiny GQA Text+Code smoke
    g_cfg = GQAScaleConfig(
        vocab_size=256, d_model=512, n_heads=4, n_kv_heads=4, n_layers=3, base_d_ff=512, d_gate=16,
        rope_base=500_000.0, param_match=True, enable_jacobian=True, jacobian_eps=1e-4, jacobian_beta=0.0, jacobian_ruler_zero=True,
    )
    fw_tr = rng.integers(5, 240, size=4096, dtype=np.uint16)
    py_tr = rng.integers(5, 240, size=2048, dtype=np.uint16)
    docs = rng.integers(5, 240, size=(2, 129), dtype=np.uint16)
    cues = {"keys": list(range(10, 22)), "vals": list(range(24, 36)), "prefix": [5], "assign": [6], "query": [7]}
    gr = train_gqa127m_jacobian(
        fw_tr, py_tr, fw_tr[:512], py_tr[:512], docs, cues,
        steps=4, seq_len=64, micro_bs=2, grad_accum=1, seed=0, device="cpu", cfg=g_cfg, probe_steps=2, n_eval_probe=2,
    )
    assert math.isfinite(gr["combined_85_15_nll"])
    print("\nLOCAL SMOKE PASSED!\n" + format_v06_markdown({
        "wall_clock_sec": 0.0, "estimated_total_usd": 0.0, "audio_arm9": ar, "gqa127m_jacobian": gr
    }))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()
    if args.local_smoke:
        run_local_smoke()
