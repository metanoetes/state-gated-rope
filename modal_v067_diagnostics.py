"""v0.6.7 Zero-Retrain Mechanistic Diagnostics on Modal H100 (~$0.40-$0.70, 1x H100, ~5-8 min).

Executes the immutable pre-registered `PREREG_V067_DIAGNOSTICS.md` suite strictly on already-persisted
124M checkpoints (ZERO retraining, respecting `PREREG_V066_CLOSURE.md`'s 1-shot stop rule):

1. **D1 (`results/v067_counterfactual_calibration.json`) — Counterfactual Preference Calibration,
   Document Clustering, Cross-Model Paired Tests, Two-Entity Distractor+Paraphrase, & FP32 Masked Control:**
   - **D1a:** Strict full-16k-filler-clean counterfactual suite (`n = 128` pairs on `n = 64` docs) across
     `T ∈ {1k, 2k, 4k, 8k, 16k}` with TWO independent unlabeled neutral baselines (`X_0_neutral` length-matched
     `" pending"` statement and `X_0_nobind` untouched raw prose), saving full per-trial `(doc_idx, s_a, s_b,
     s_0_neutral, s_0_nobind)` arrays for exact 64-doc clustered SE/t/p and exact paired cross-model tests.
   - **D1b:** Two-entity distractor swaps (`ent_1 -> A, ent_2 -> B` vs. `ent_1 -> B, ent_2 -> A`, both candidate
     tokens present in both contexts so unigram copying gives 0) with matched cue AND zero-overlap paraphrased cue.
   - **D1c:** Exact 4-way masked-local sanity check (`{bf16, fp32} × {raw_clock, rebased_clock}`) on `n = 64`
     unique documents at `T = 16,384` resolving `v0.6.6`'s `0.0078125` (`1 bf16 ULP`) residual.

2. **D2 (`results/v067_vault_attention_audit.json`) — Direct Vault Attention-Mass Measurement &
   Head-Selective Causal Masking (Direct Causal Test of Remark 1):**
   - **D2a:** Exact `fp32` softmax distant attention mass (`n < 14,336`), max distant weight, and virtual-sink
     mass across all 12 layers × 12 heads on the `1,024` scored targets of `n = 64` `16k` docs, split by
     `distant_only_bigram` (`19.84%`) vs. `non_bigram_complement` (`80.16%`), parity-checked vs. native `model(x)`.
   - **D2b:** Head-selective `Mask2k` at fixed `T = 16,384` (`intact_16k`, `mask_all_heads`, `mask_vault_only`,
     `mask_nonvault_only`) plus continuous vault distant-logit bias sweep `δ ∈ {-1.0, -2.0, -4.0}` strictly
     on distant keys `n < 14,336` of vault heads `0:3` across all 12 layers.

Usage:
  # Local CPU smoke test ($0):
  .venv/bin/python modal_v067_diagnostics.py --local-smoke

  # Run 1x H100 diagnostics on Modal (~5-8 min, ~$0.40-$0.70):
  MODAL_CONFIG_PATH=.modal.toml .venv/bin/modal run modal_v067_diagnostics.py
"""

from __future__ import annotations

import argparse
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
)
from modal_v064_closure import (
    H100_RATE_PER_SEC,
    _paired_summary,
    build_prefix_utilization_masks,
)
from modal_v066_closure import (
    _CF_ENTITY_CANDIDATES,
    _CF_VALUE_CANDIDATES,
    _sdpa_block_local,
)


# ---------------------------------------------------------------------------
# Statistical Helpers: Document-Clustered Inference & Exact Paired McNemar
# ---------------------------------------------------------------------------


def _clustered_summary(values: np.ndarray, cluster_ids: np.ndarray) -> Dict[str, Any]:
    """Compute cluster-level paired summary by averaging within each unique document cluster first."""
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(cluster_ids, dtype=np.int64)
    uniq = np.unique(c)
    c_means = np.array([v[c == u].mean() for u in uniq], dtype=np.float64)
    res = _paired_summary(c_means)
    res["n_clusters"] = int(len(uniq))
    res["n_trials"] = int(len(v))
    return res


def _exact_mcnemar(hit_a: np.ndarray, hit_b: np.ndarray) -> Dict[str, Any]:
    """Exact two-sided paired McNemar test on binary trial outcomes `hit_a` vs. `hit_b`."""
    a = np.asarray(hit_a, dtype=bool)
    b = np.asarray(hit_b, dtype=bool)
    assert a.shape == b.shape
    both = int(np.sum(a & b))
    only_a = int(np.sum(a & (~b)))
    only_b = int(np.sum((~a) & b))
    neither = int(np.sum((~a) & (~b)))
    n_disc = only_a + only_b
    if n_disc == 0:
        pval = 1.0
    else:
        k = min(only_a, only_b)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
        pval = min(1.0, 2.0 * tail)
    return {
        "n": int(len(a)),
        "hits_a": int(a.sum()),
        "hits_b": int(b.sum()),
        "both_hit": both,
        "only_a": only_a,
        "only_b": only_b,
        "neither": neither,
        "p_exact_two_sided": float(f"{pval:.6g}"),
    }


def _summarize_cf_arrays(
    doc_ids: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    s_0_neutral: Optional[np.ndarray] = None,
    s_0_nobind: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute raw + neutral-calibrated counterfactual metrics with trial & 64-doc clustered stats."""
    deltas = 0.5 * (s_a - s_b)
    bias_b = 0.5 * (s_a + s_b)
    raw_side = 0.5 * ((s_a > 0.0).astype(np.float64) + (s_b < 0.0).astype(np.float64))
    raw_both = ((s_a > 0.0) & (s_b < 0.0)).astype(np.float64)
    pos_frac = (deltas > 0.0).astype(np.float64)

    out: Dict[str, Any] = {
        "delta_cf_trial": _paired_summary(deltas),
        "delta_cf_doc_clustered": _clustered_summary(deltas, doc_ids),
        "abs_bias_mean": round(float(np.abs(bias_b).mean()), 5),
        "abs_bias_median": round(float(np.median(np.abs(bias_b))), 5),
        "raw_side_acc": round(float(raw_side.mean()), 5),
        "raw_both_way_acc": round(float(raw_both.mean()), 5),
        "raw_both_way_hits": int(raw_both.sum()),
        "delta_positive_frac": round(float(pos_frac.mean()), 5),
        "delta_positive_hits": int(pos_frac.sum()),
    }

    for label, s0 in (("cal_neutral", s_0_neutral), ("cal_nobind", s_0_nobind)):
        if s0 is None:
            continue
        sa_c = s_a - s0
        sb_c = s_b - s0
        c_side = 0.5 * ((sa_c > 0.0).astype(np.float64) + (sb_c < 0.0).astype(np.float64))
        c_both = ((sa_c > 0.0) & (sb_c < 0.0)).astype(np.float64)
        resid_b = 0.5 * (sa_c + sb_c)
        out[label] = {
            "side_acc": round(float(c_side.mean()), 5),
            "both_way_acc": round(float(c_both.mean()), 5),
            "both_way_hits": int(c_both.sum()),
            "side_acc_doc_clustered": _clustered_summary(c_side, doc_ids),
            "both_way_doc_clustered": _clustered_summary(c_both, doc_ids),
            "abs_resid_bias_mean": round(float(np.abs(resid_b).mean()), 5),
            "abs_resid_bias_median": round(float(np.median(np.abs(resid_b))), 5),
            "corr_b_s0": round(float(np.corrcoef(bias_b, s0)[0, 1]), 5) if np.std(bias_b) > 0 and np.std(s0) > 0 else None,
        }
    return out


# ---------------------------------------------------------------------------
# D1a & D1b Suite Builders (Strict Full-16k Filler Cleanliness!)
# ---------------------------------------------------------------------------


def build_clean_counterfactual_suite(
    docs_arr: np.ndarray,
    enc: Any,
    horizons: Sequence[int] = (1024, 2048, 4096, 8192, 16384),
    n_pairs: int = 128,
    fact_offset: int = 128,
    neutral_word: str = " pending",
    neutral_word_2: str = " unknown",
) -> Dict[str, Any]:
    """Build full-16k-filler-clean single-fact (D1a) and two-entity distractor+paraphrase (D1b) suites."""
    entities = [e for e in _CF_ENTITY_CANDIDATES if len(enc.encode_ordinary(e)) == 1]
    values = [v for v in _CF_VALUE_CANDIDATES if len(enc.encode_ordinary(v)) == 1]
    tok_n1_list = enc.encode_ordinary(neutral_word)
    tok_n2_list = enc.encode_ordinary(neutral_word_2)
    assert len(tok_n1_list) == 1 and len(tok_n2_list) == 1
    tok_n1, tok_n2 = int(tok_n1_list[0]), int(tok_n2_list[0])
    assert len(entities) >= 16 and len(values) >= 16

    n_docs, doc_cols = docs_arr.shape
    max_seq = doc_cols - 1
    valid_horizons = [int(h) for h in horizons if int(h) <= max_seq]

    val_tok_map = {v: int(enc.encode_ordinary(v)[0]) for v in values}
    rng = np.random.default_rng(2026067)
    trials: List[Dict[str, Any]] = []
    full_filler_clean_count = 0

    for ti in range(n_pairs):
        doc_idx = ti % n_docs
        doc = docs_arr[doc_idx]
        full_doc_set = set(int(x) for x in doc[:max_seq])
        cand_vals = [v for v in values if val_tok_map[v] not in full_doc_set]
        is_full_clean = len(cand_vals) >= 2
        if is_full_clean:
            full_filler_clean_count += 1
        else:
            cand_vals = values
        idx_ab = rng.choice(len(cand_vals), size=2, replace=False)
        val_a, val_b = cand_vals[int(idx_ab[0])], cand_vals[int(idx_ab[1])]
        tok_a, tok_b = val_tok_map[val_a], val_tok_map[val_b]

        ent_1 = entities[ti % len(entities)]
        ent_2 = entities[(ti + 7) % len(entities)]
        assert ent_1 != ent_2

        # --- D1a Single-fact + length-matched neutral statement ---
        fp1 = f"\nNote: The assigned code word for{ent_1} is"
        fs1 = ".\n"
        q_matched = f"\nReminder: The assigned code word for{ent_1} is"
        q_para = f"\nQuestion: What secret label belongs to{ent_1}? Answer:"

        fp1_ids = enc.encode_ordinary(fp1)
        fs1_ids = enc.encode_ordinary(fs1)
        qm_ids = enc.encode_ordinary(q_matched)
        qp_ids = enc.encode_ordinary(q_para)

        for v_str, v_tok in ((val_a, tok_a), (val_b, tok_b), (neutral_word, tok_n1)):
            assert enc.encode_ordinary(fp1 + v_str) == fp1_ids + [v_tok], (fp1, v_str)
            assert enc.encode_ordinary(q_matched + v_str) == qm_ids + [v_tok], (q_matched, v_str)
            assert enc.encode_ordinary(q_para + v_str) == qp_ids + [v_tok], (q_para, v_str)

        fact_a = np.asarray(fp1_ids + [tok_a] + fs1_ids, dtype=np.int64)
        fact_b = np.asarray(fp1_ids + [tok_b] + fs1_ids, dtype=np.int64)
        fact_0 = np.asarray(fp1_ids + [tok_n1] + fs1_ids, dtype=np.int64)
        assert len(fact_a) == len(fact_b) == len(fact_0)

        # --- D1b Two-entity distractor swap (BOTH val_a & val_b appear in BOTH X_A & X_B!) ---
        # Alternate entity order (ent_1 first on even trials, ent_2 first on odd trials)
        if ti % 2 == 0:
            s_a_txt = f"\nNote: The assigned code word for{ent_1} is{val_a}. The assigned code word for{ent_2} is{val_b}.\n"
            s_b_txt = f"\nNote: The assigned code word for{ent_1} is{val_b}. The assigned code word for{ent_2} is{val_a}.\n"
            s_0_txt = f"\nNote: The assigned code word for{ent_1} is{neutral_word}. The assigned code word for{ent_2} is{neutral_word_2}.\n"
        else:
            s_a_txt = f"\nNote: The assigned code word for{ent_2} is{val_b}. The assigned code word for{ent_1} is{val_a}.\n"
            s_b_txt = f"\nNote: The assigned code word for{ent_2} is{val_a}. The assigned code word for{ent_1} is{val_b}.\n"
            s_0_txt = f"\nNote: The assigned code word for{ent_2} is{neutral_word_2}. The assigned code word for{ent_1} is{neutral_word}.\n"

        bind_a = np.asarray(enc.encode_ordinary(s_a_txt), dtype=np.int64)
        bind_b = np.asarray(enc.encode_ordinary(s_b_txt), dtype=np.int64)
        bind_0 = np.asarray(enc.encode_ordinary(s_0_txt), dtype=np.int64)
        assert len(bind_a) == len(bind_b) == len(bind_0), (len(bind_a), len(bind_b), len(bind_0))
        assert tok_a in bind_a and tok_b in bind_a and tok_a in bind_b and tok_b in bind_b

        trials.append(
            {
                "trial_id": ti,
                "doc_idx": int(doc_idx),
                "full_filler_clean": bool(is_full_clean),
                "entity": ent_1.strip(),
                "distractor_entity": ent_2.strip(),
                "target_first": bool(ti % 2 == 0),
                "val_a": val_a.strip(),
                "val_b": val_b.strip(),
                "tok_a": tok_a,
                "tok_b": tok_b,
                "fact_a": fact_a,
                "fact_b": fact_b,
                "fact_0": fact_0,
                "bind_a": bind_a,
                "bind_b": bind_b,
                "bind_0": bind_0,
                "query_matched": np.asarray(qm_ids, dtype=np.int64),
                "query_para": np.asarray(qp_ids, dtype=np.int64),
            }
        )

    return {
        "n_pairs": len(trials),
        "n_docs": int(n_docs),
        "full_filler_clean_pairs": int(full_filler_clean_count),
        "horizons": valid_horizons,
        "fact_offset": int(fact_offset),
        "trials": trials,
    }


def _assemble_seq(
    doc: np.ndarray,
    fact_arr: Optional[np.ndarray],
    q_arr: np.ndarray,
    seq_len: int,
    fact_offset: int,
) -> np.ndarray:
    """Assemble exact length-`seq_len` sequence with optional `fact_arr` at `fact_offset` and `q_arr` at end."""
    doc_tail = doc[len(doc) - 1 - seq_len : len(doc) - 1].astype(np.int64).copy()
    assert len(doc_tail) == seq_len
    if fact_arr is not None:
        fo = min(fact_offset, seq_len - len(q_arr) - len(fact_arr) - 8)
        assert fo >= 0
        doc_tail[fo : fo + len(fact_arr)] = fact_arr
    doc_tail[seq_len - len(q_arr) :] = q_arr
    return doc_tail


@torch.no_grad()
def evaluate_d1a_calibrated(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    suite: Dict[str, Any],
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Run D1a (`X_A`, `X_B`, `X_0_neutral`, `X_0_nobind`) across all horizons, returning summaries + raw arrays."""
    model.eval()
    trials = suite["trials"]
    horizons = suite["horizons"]
    fact_offset = int(suite["fact_offset"])
    doc_ids = np.array([tr["doc_idx"] for tr in trials], dtype=np.int64)

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )

    out_h: Dict[str, Any] = {}
    for H_len in horizons:
        s_a = np.zeros(len(trials), dtype=np.float64)
        s_b = np.zeros(len(trials), dtype=np.float64)
        s_0n = np.zeros(len(trials), dtype=np.float64)
        s_0nb = np.zeros(len(trials), dtype=np.float64)
        pos_pos = torch.tensor([H_len - 1], device=device, dtype=torch.long)

        for ti, tr in enumerate(trials):
            doc = docs_arr[tr["doc_idx"]]
            q_arr = tr["query_matched"]
            xa = torch.from_numpy(_assemble_seq(doc, tr["fact_a"], q_arr, H_len, fact_offset)).unsqueeze(0).to(device)
            xb = torch.from_numpy(_assemble_seq(doc, tr["fact_b"], q_arr, H_len, fact_offset)).unsqueeze(0).to(device)
            x0n = torch.from_numpy(_assemble_seq(doc, tr["fact_0"], q_arr, H_len, fact_offset)).unsqueeze(0).to(device)
            x0nb = torch.from_numpy(_assemble_seq(doc, None, q_arr, H_len, fact_offset)).unsqueeze(0).to(device)

            # Batch the 4 contexts together (B=4) for fast H100 FA3 throughput!
            x_batch = torch.cat([xa, xb, x0n, x0nb], dim=0)
            with amp_ctx:
                lg, _, _ = model(x_batch, logits_positions=pos_pos)
            lp = F.log_softmax(lg.float().squeeze(1), dim=-1)  # (4, V)
            ta, tb = tr["tok_a"], tr["tok_b"]
            s_vec = (lp[:, ta] - lp[:, tb]).cpu().numpy()
            s_a[ti], s_b[ti], s_0n[ti], s_0nb[ti] = float(s_vec[0]), float(s_vec[1]), float(s_vec[2]), float(s_vec[3])

        summary = _summarize_cf_arrays(doc_ids, s_a, s_b, s_0_neutral=s_0n, s_0_nobind=s_0nb)
        summary["raw_trials"] = {
            "doc_idx": [int(x) for x in doc_ids.tolist()],
            "s_a": [round(float(x), 6) for x in s_a.tolist()],
            "s_b": [round(float(x), 6) for x in s_b.tolist()],
            "s_0_neutral": [round(float(x), 6) for x in s_0n.tolist()],
            "s_0_nobind": [round(float(x), 6) for x in s_0nb.tolist()],
        }
        out_h[f"T{H_len}"] = summary
    return out_h


@torch.no_grad()
def evaluate_d1b_entity_binding(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    suite: Dict[str, Any],
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Run D1b two-entity distractor swap (matched cue + paraphrased cue) across all horizons."""
    model.eval()
    trials = suite["trials"]
    horizons = suite["horizons"]
    fact_offset = int(suite["fact_offset"])
    doc_ids = np.array([tr["doc_idx"] for tr in trials], dtype=np.int64)

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )

    out_cues: Dict[str, Any] = {}
    for cue_name, q_key in (("bind_matched_cue", "query_matched"), ("bind_paraphrased_cue", "query_para")):
        out_h: Dict[str, Any] = {}
        for H_len in horizons:
            s_a = np.zeros(len(trials), dtype=np.float64)
            s_b = np.zeros(len(trials), dtype=np.float64)
            s_0n = np.zeros(len(trials), dtype=np.float64)
            pos_pos = torch.tensor([H_len - 1], device=device, dtype=torch.long)

            for ti, tr in enumerate(trials):
                doc = docs_arr[tr["doc_idx"]]
                q_arr = tr[q_key]
                xa = torch.from_numpy(_assemble_seq(doc, tr["bind_a"], q_arr, H_len, fact_offset)).unsqueeze(0).to(device)
                xb = torch.from_numpy(_assemble_seq(doc, tr["bind_b"], q_arr, H_len, fact_offset)).unsqueeze(0).to(device)
                x0 = torch.from_numpy(_assemble_seq(doc, tr["bind_0"], q_arr, H_len, fact_offset)).unsqueeze(0).to(device)
                x_batch = torch.cat([xa, xb, x0], dim=0)
                with amp_ctx:
                    lg, _, _ = model(x_batch, logits_positions=pos_pos)
                lp = F.log_softmax(lg.float().squeeze(1), dim=-1)
                ta, tb = tr["tok_a"], tr["tok_b"]
                s_vec = (lp[:, ta] - lp[:, tb]).cpu().numpy()
                s_a[ti], s_b[ti], s_0n[ti] = float(s_vec[0]), float(s_vec[1]), float(s_vec[2])

            summary = _summarize_cf_arrays(doc_ids, s_a, s_b, s_0_neutral=s_0n, s_0_nobind=None)
            summary["raw_trials"] = {
                "doc_idx": [int(x) for x in doc_ids.tolist()],
                "s_a": [round(float(x), 6) for x in s_a.tolist()],
                "s_b": [round(float(x), 6) for x in s_b.tolist()],
                "s_0_neutral": [round(float(x), 6) for x in s_0n.tolist()],
            }
            out_h[f"T{H_len}"] = summary
        out_cues[cue_name] = out_h
    return out_cues


# ---------------------------------------------------------------------------
# D1c: Exact FP32 & Clock-Rebased Masked Control (Resolves 0.0078125 Residual)
# ---------------------------------------------------------------------------


def _attn_forward_masked_local_rebasable(
    attn: ScaleAttentionArm,
    x: torch.Tensor,
    local_start: int,
    rebase_local_clock: bool = False,
    reset_local_ema: bool = False,
) -> torch.Tensor:
    """Masked-local attention with optional clock rebasing and EMA reset at `local_start`."""
    B, T, D = x.shape
    assert attn.arm in attn.DEKKER_60_4_ARMS and attn.arm in attn.QK_ONLY_DEKKER_60_4_ARMS
    qkv_184 = attn.qkv(x).view(B, T, attn.n_heads, 3 * attn.d_head - 8)
    if attn.arm in attn.EMA_DEKKER_60_4_ARMS:
        if reset_local_ema and 0 < local_start < T:
            g_pre, _, _ = attn.ema_gate(x[:, :local_start])
            g_loc, _, _ = attn.ema_gate(x[:, local_start:])
            g = torch.cat([g_pre, g_loc], dim=-1)
        else:
            g, _, _ = attn.ema_gate(x)
    else:
        g = torch.sigmoid(attn.unary_gate(x).float()).transpose(1, 2)
    if rebase_local_clock and 0 < local_start < T:
        # Compute local cumsum independently on [local_start:T] rather than subtracting C_{local_start-1}
        # post-cumsum: eliminates fp32 ULP cancellation (~5e-4 at C_{14335} ~ 6k-12k) while staying
        # mathematically identical for every relative difference C_m - C_n within [local_start:T].
        clock_pre = torch.cumsum(g[:, :, :local_start], dim=-1)
        clock_loc = torch.cumsum(g[:, :, local_start:], dim=-1)
        clock = torch.cat([clock_pre, clock_loc], dim=-1)
    else:
        clock = torch.cumsum(g, dim=-1)
    lambdas = F.softplus(attn.spiral_eta.float())
    q_64, k_64, v_64 = _fused_qkv_dekker_60_4_qk_fwd_op(qkv_184, clock, lambdas, attn.inv_freq)
    q_64 = attn._apply_vault_query_mscale(q_64, 0)
    attn_out = _sdpa_block_local(q_64, k_64, v_64, local_start=local_start, keep_sink_k=0)
    out_btd = attn_out.transpose(1, 2).contiguous().view(B, T, D)
    return attn.o_proj(out_btd)


@torch.no_grad()
def forward_masked_local_rebasable(
    model: CausalBPETransformer,
    idx: torch.Tensor,
    logits_positions: torch.Tensor,
    local_start: int,
    rebase_local_clock: bool = False,
    reset_local_ema: bool = False,
) -> torch.Tensor:
    x = model.tok_emb(idx)
    for blk in model.blocks:
        x = x + _attn_forward_masked_local_rebasable(
            blk.attn, blk.norm1(x), local_start=local_start, rebase_local_clock=rebase_local_clock, reset_local_ema=reset_local_ema
        )
        x = x + blk.fc2(F.gelu(blk.fc1(blk.norm2(x)), approximate="tanh"))
    x = model.final_norm(x)
    return model.lm_head(x[:, logits_positions, :])


@torch.no_grad()
def evaluate_d1c_fp32_masked_sanity(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    suite: Dict[str, Any],
    n_check: int = 64,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run 5-way masked control decomposing bf16 rounding, ΔC shift, and Layer-1 EMA boundary state."""
    model.eval()
    trials = suite["trials"][: min(n_check, len(suite["trials"]))]
    H_max = int(max(suite["horizons"]))
    local_start = H_max - 2048 if H_max >= 4096 else max(1, H_max // 2)
    fact_offset = int(suite["fact_offset"])
    pos_pos = torch.tensor([H_max - 1], device=device, dtype=torch.long)

    modes = [
        ("bf16_raw_clock", True, False, False),
        ("bf16_rebased_clock", True, True, False),
        ("fp32_raw_clock", False, False, False),
        ("fp32_rebased_clock", False, True, False),
        ("fp32_reset_ema_and_clock", False, True, True),
    ]
    out: Dict[str, Any] = {"T": H_max, "local_start": local_start, "n_checked": len(trials), "modes": {}}

    for mname, use_bf16, rebase, reset_ema in modes:
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (use_bf16 and device.startswith("cuda"))
            else torch.autocast(device_type="cpu", enabled=False)
        )
        deltas = np.zeros(len(trials), dtype=np.float64)
        max_logit_diffs = np.zeros(len(trials), dtype=np.float64)
        for ti, tr in enumerate(trials):
            doc = docs_arr[tr["doc_idx"]]
            q_arr = tr["query_matched"]
            xa = torch.from_numpy(_assemble_seq(doc, tr["fact_a"], q_arr, H_max, fact_offset)).unsqueeze(0).to(device)
            xb = torch.from_numpy(_assemble_seq(doc, tr["fact_b"], q_arr, H_max, fact_offset)).unsqueeze(0).to(device)
            with amp_ctx:
                lga = forward_masked_local_rebasable(
                    model, xa, pos_pos, local_start=local_start, rebase_local_clock=rebase, reset_local_ema=reset_ema
                )
                lgb = forward_masked_local_rebasable(
                    model, xb, pos_pos, local_start=local_start, rebase_local_clock=rebase, reset_local_ema=reset_ema
                )
            lga_f = lga.float().squeeze(0).squeeze(0)
            lgb_f = lgb.float().squeeze(0).squeeze(0)
            max_logit_diffs[ti] = float((lga_f - lgb_f).abs().max().item())
            lpa = F.log_softmax(lga_f, dim=-1)
            lpb = F.log_softmax(lgb_f, dim=-1)
            ta, tb = tr["tok_a"], tr["tok_b"]
            s_a = float((lpa[ta] - lpa[tb]).item())
            s_b = float((lpb[ta] - lpb[tb]).item())
            deltas[ti] = 0.5 * (s_a - s_b)
        out["modes"][mname] = {
            "max_abs_delta_cf": float(f"{np.abs(deltas).max():.8g}"),
            "mean_abs_delta_cf": float(f"{np.abs(deltas).mean():.8g}"),
            "signed_mean_delta_cf": float(f"{deltas.mean():.8g}"),
            "max_abs_vocab_logit_diff": float(f"{max_logit_diffs.max():.8g}"),
            "nonzero_count": int(np.sum(np.abs(deltas) > 0.0)),
            "passed_1e4": bool(float(np.abs(deltas).max()) < 1e-4),
            "passed_1e5": bool(float(np.abs(deltas).max()) < 1e-5),
            "passed_1e6": bool(float(np.abs(deltas).max()) < 1e-6),
        }
    return out


# ---------------------------------------------------------------------------
# D2: Direct Vault Attention-Mass Measurement & Head-Selective Causal Masking
# ---------------------------------------------------------------------------


def _prep_dekker_qkv_and_meta(
    attn: ScaleAttentionArm,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]:
    """Compute exact `(q_64, k_64, v_64, clock, v_rot_on, sink_kv, consult_rho)` matching `ScaleAttentionArm.forward`."""
    B, T, _ = x.shape
    assert attn.arm in attn.DEKKER_60_4_ARMS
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

    sink_kv = (
        attn._build_virtual_sink_kv(B, T, x.device, q_64.dtype)
        if attn.arm in attn.SINK_CONSULT_DEKKER_60_4_ARMS
        else None
    )
    rho = (
        torch.sigmoid(attn.consult_gate(x).float()).transpose(1, 2)
        if attn.arm in attn.SINK_CONSULT_DEKKER_60_4_ARMS
        else None
    )
    return q_64, k_64, v_64, clock, v_rot_on, sink_kv, rho


def _finish_dekker_out(
    attn: ScaleAttentionArm,
    attn_out: torch.Tensor,
    clock: torch.Tensor,
    v_rot_on: bool,
    rho: Optional[torch.Tensor],
    B: int,
    T: int,
    D: int,
) -> torch.Tensor:
    if rho is not None:
        attn_out = attn_out * rho.to(attn_out.dtype).unsqueeze(-1)
    if v_rot_on:
        out_btd = _fused_out_rotary_btd_fwd_op(attn_out, clock, attn.inv_freq)
    else:
        out_btd = attn_out.transpose(1, 2).contiguous().view(B, T, D)
    return attn.o_proj(out_btd)


def _chunked_local_exact_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    local_start: int,
    target_start: int,
    sink_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    vault_dist_bias: float = 0.0,
    n_vault_heads: int = 3,
    collect_stats: bool = False,
    chunk_q: int = 256,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """Exact prefix FA3 + chunked fp32 attention over `[local_start:T]` for exact mass stats & vault bias δ.

    For `m < local_start`, executes standard causal FA3.
    For `m ∈ [local_start, T)`, computes exact `fp32` `Q_m K^T / sqrt(d)` in query chunks of `chunk_q`,
    applying optional scalar bias `vault_dist_bias` strictly to keys `n < local_start` on heads `0..n_vault_heads-1`,
    and (when `collect_stats=True`) returns exact per-head distant mass, max distant weight, and sink mass
    for the scored target window `m ∈ [target_start, T)`.
    """
    B, H, T, Dh = q.shape
    device = q.device
    dtype = q.dtype
    scale = 1.0 / math.sqrt(float(Dh))

    # 1. Prefix [0 : local_start] via native FA3
    if sink_kv is not None:
        k_s, v_s = sink_kv
        q_pre_ext = torch.cat([torch.zeros((B, H, 1, Dh), device=device, dtype=dtype), q[:, :, :local_start]], dim=2)
        out_pre = F.scaled_dot_product_attention(
            q_pre_ext,
            torch.cat([k_s, k[:, :, :local_start]], dim=2),
            torch.cat([v_s, v[:, :, :local_start]], dim=2),
            is_causal=True,
        )[:, :, 1:, :]
        k_all = torch.cat([k_s, k], dim=2)  # index 0 is sink; real keys at 1..T (distant = 1..local_start)
        v_all = torch.cat([v_s, v], dim=2)
        key_offset = 1
    else:
        out_pre = F.scaled_dot_product_attention(
            q[:, :, :local_start], k[:, :, :local_start], v[:, :, :local_start], is_causal=True
        )
        k_all = k
        v_all = v
        key_offset = 0

    k_all_f = k_all.float()
    v_all_f = v_all.float()
    k_total = k_all.shape[2]
    key_idx = torch.arange(k_total, device=device)

    L_loc = T - local_start
    out_loc = torch.empty((B, H, L_loc, Dh), device=device, dtype=dtype)

    L_tgt = T - target_start
    dist_mass = torch.zeros((B, H, L_tgt), device=device, dtype=torch.float32) if collect_stats else None
    max_dist_w = torch.zeros((B, H, L_tgt), device=device, dtype=torch.float32) if collect_stats else None
    sink_mass = torch.zeros((B, H, L_tgt), device=device, dtype=torch.float32) if (collect_stats and sink_kv is not None) else None

    for q0 in range(local_start, T, chunk_q):
        q1 = min(T, q0 + chunk_q)
        qc = q[:, :, q0:q1].float()  # (B, H, C, Dh)
        scores = torch.matmul(qc, k_all_f.transpose(-2, -1)) * scale  # (B, H, C, K_tot)
        q_pos = torch.arange(q0, q1, device=device).view(1, 1, -1, 1)  # real query positions
        causal_mask = key_idx.view(1, 1, 1, -1) > (q_pos + key_offset)
        scores = scores.masked_fill(causal_mask, float("-inf"))

        if vault_dist_bias != 0.0 and n_vault_heads > 0 and local_start > 0:
            scores[:, :n_vault_heads, :, key_offset : key_offset + local_start] += float(vault_dist_bias)

        probs = torch.softmax(scores, dim=-1)  # (B, H, C, K_tot)
        out_c = torch.matmul(probs, v_all_f).to(dtype)
        out_loc[:, :, q0 - local_start : q1 - local_start] = out_c

        if collect_stats and q1 > target_start:
            s_lo = max(q0, target_start)
            c_lo = s_lo - q0
            c_hi = q1 - q0
            t_lo = s_lo - target_start
            t_hi = q1 - target_start
            p_dist = probs[:, :, c_lo:c_hi, key_offset : key_offset + local_start]
            assert dist_mass is not None and max_dist_w is not None
            dist_mass[:, :, t_lo:t_hi] = p_dist.sum(dim=-1)
            max_dist_w[:, :, t_lo:t_hi] = p_dist.max(dim=-1).values if local_start > 0 else 0.0
            if sink_mass is not None:
                sink_mass[:, :, t_lo:t_hi] = probs[:, :, c_lo:c_hi, 0]

    stats = None
    if collect_stats:
        stats = {"dist_mass": dist_mass, "max_dist_w": max_dist_w, "sink_mass": sink_mass}
    return torch.cat([out_pre, out_loc], dim=2), stats


@torch.no_grad()
def forward_head_selective_intervention(
    model: CausalBPETransformer,
    idx: torch.Tensor,
    logits_positions: torch.Tensor,
    local_start: int,
    mode: str,
    target_start: int,
    vault_dist_bias: float = 0.0,
    collect_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
    """Run head-selective masking or exact attention-mass / vault-bias replay across all layers.

    Supported `mode`:
      - `intact_exact`: exact chunked fp32 replay (parity check + optional attention-mass stats)
      - `mask_all_heads`: all heads masked to `[local_start:T]` via native FA3
      - `mask_vault_only`: ONLY heads `0..n_vault-1` masked to `[local_start:T]`; remaining heads intact `16k`
      - `mask_nonvault_only`: ONLY heads `n_vault..H-1` masked to `[local_start:T]`; vault heads intact `16k`
      - `vault_bias`: add `vault_dist_bias` to distant keys `n < local_start` strictly on vault heads `0..n_vault-1`
    """
    x = model.tok_emb(idx)
    B, T, D = x.shape
    layer_stats: Optional[List[Dict[str, torch.Tensor]]] = [] if collect_stats else None

    for blk in model.blocks:
        attn = blk.attn
        xn = blk.norm1(x)
        q_64, k_64, v_64, clock, v_rot_on, sink_kv, rho = _prep_dekker_qkv_and_meta(attn, xn)
        nv = attn.n_vault_heads if attn.n_vault_heads > 0 else 3  # role-split vault slice 0:3

        if mode == "mask_all_heads":
            attn_out = _sdpa_block_local(q_64, k_64, v_64, local_start=local_start, keep_sink_k=0, sink_kv=sink_kv)
        elif mode == "mask_vault_only":
            sk_v = (sink_kv[0][:, :nv], sink_kv[1][:, :nv]) if sink_kv is not None else None
            sk_nv = (sink_kv[0][:, nv:], sink_kv[1][:, nv:]) if sink_kv is not None else None
            out_v = _sdpa_block_local(q_64[:, :nv], k_64[:, :nv], v_64[:, :nv], local_start=local_start, keep_sink_k=0, sink_kv=sk_v)
            out_nv = _sdpa_block_local(q_64[:, nv:], k_64[:, nv:], v_64[:, nv:], local_start=0, keep_sink_k=0, sink_kv=sk_nv)
            attn_out = torch.cat([out_v, out_nv], dim=1)
        elif mode == "mask_nonvault_only":
            sk_v = (sink_kv[0][:, :nv], sink_kv[1][:, :nv]) if sink_kv is not None else None
            sk_nv = (sink_kv[0][:, nv:], sink_kv[1][:, nv:]) if sink_kv is not None else None
            out_v = _sdpa_block_local(q_64[:, :nv], k_64[:, :nv], v_64[:, :nv], local_start=0, keep_sink_k=0, sink_kv=sk_v)
            out_nv = _sdpa_block_local(q_64[:, nv:], k_64[:, nv:], v_64[:, nv:], local_start=local_start, keep_sink_k=0, sink_kv=sk_nv)
            attn_out = torch.cat([out_v, out_nv], dim=1)
        elif mode in ("intact_exact", "vault_bias"):
            bias = vault_dist_bias if mode == "vault_bias" else 0.0
            attn_out, st = _chunked_local_exact_sdpa(
                q_64,
                k_64,
                v_64,
                local_start=local_start,
                target_start=target_start,
                sink_kv=sink_kv,
                vault_dist_bias=bias,
                n_vault_heads=nv,
                collect_stats=collect_stats,
            )
            if collect_stats and st is not None and layer_stats is not None:
                layer_stats.append(st)
        else:
            raise ValueError(f"Unknown mode={mode!r}")

        x = x + _finish_dekker_out(attn, attn_out, clock, v_rot_on, rho, B, T, D)
        x = x + blk.fc2(F.gelu(blk.fc1(blk.norm2(x)), approximate="tanh"))

    x = model.final_norm(x)
    return model.lm_head(x[:, logits_positions, :]), layer_stats


@torch.no_grad()
def evaluate_d2_vault_audit(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    mask_bundle: Dict[str, Any],
    run_vault_bias_sweep: bool = False,
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Run D2a (exact per-layer/head distant attention mass) + D2b (head-selective masking + vault bias sweep)."""
    model.eval()
    n_docs, _ = docs_arr.shape
    seq_len = int(mask_bundle["seq_len"])
    local_start = int(mask_bundle["local_start"])
    target_len = int(mask_bundle["target_len"])
    target_start = seq_len - target_len
    n_layers = len(model.blocks)
    n_heads = model.blocks[0].attn.n_heads
    n_vault = model.blocks[0].attn.n_vault_heads

    ext_masks = dict(mask_bundle["masks"])
    ext_masks["non_bigram_complement"] = ~ext_masks["distant_only_bigram"]

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )

    modes: List[Tuple[str, str, float]] = [
        ("intact_native", "native", 0.0),
        ("intact_exact", "intact_exact", 0.0),
        ("mask_all_heads", "mask_all_heads", 0.0),
        ("mask_vault_only", "mask_vault_only", 0.0),
        ("mask_nonvault_only", "mask_nonvault_only", 0.0),
    ]
    if run_vault_bias_sweep:
        modes += [
            ("vault_bias_m1", "vault_bias", -1.0),
            ("vault_bias_m2", "vault_bias", -2.0),
            ("vault_bias_m4", "vault_bias", -4.0),
        ]

    cond_losses: Dict[str, np.ndarray] = {m[0]: np.zeros((n_docs, target_len), dtype=np.float64) for m in modes}
    pos_tail = torch.arange(target_start, seq_len, device=device, dtype=torch.long)

    # Accumulators for D2a attention-mass statistics split by bucket
    stat_buckets = ("all_target", "distant_only_bigram", "non_bigram_complement")
    sum_dist_mass = {b: np.zeros((n_layers, n_heads), dtype=np.float64) for b in stat_buckets}
    sum_max_dist_w = {b: np.zeros((n_layers, n_heads), dtype=np.float64) for b in stat_buckets}
    sum_sink_mass = {b: np.zeros((n_layers, n_heads), dtype=np.float64) for b in stat_buckets}
    cnt_bucket = {b: 0 for b in stat_buckets}
    has_sink = False

    # Also track per-mode vault distant mass on the continuous sweep!
    sweep_dist_mass: Dict[str, Dict[str, List[float]]] = {
        m[0]: {b: [] for b in stat_buckets} for m in modes if m[1] in ("intact_exact", "vault_bias")
    }

    for d in range(n_docs):
        doc = docs_arr[d]
        x = torch.from_numpy(doc[:seq_len].astype(np.int64)).unsqueeze(0).to(device)
        y_tail = torch.from_numpy(doc[target_start + 1 : seq_len + 1].astype(np.int64)).to(device)

        with amp_ctx:
            for cname, mtype, bias in modes:
                if mtype == "native":
                    lg, _, _ = model(x, logits_positions=pos_tail)
                    st_list = None
                else:
                    need_stats = (mtype == "intact_exact") or (mtype == "vault_bias")
                    lg, st_list = forward_head_selective_intervention(
                        model,
                        x,
                        pos_tail,
                        local_start=local_start,
                        mode=mtype,
                        target_start=target_start,
                        vault_dist_bias=bias,
                        collect_stats=need_stats,
                    )
                cond_losses[cname][d] = F.cross_entropy(lg.float().squeeze(0), y_tail, reduction="none").cpu().numpy()

                if st_list is not None:
                    # Stack (L, H, target_len)
                    dm = torch.stack([s["dist_mass"].squeeze(0) for s in st_list], dim=0).cpu().numpy()
                    mw = torch.stack([s["max_dist_w"].squeeze(0) for s in st_list], dim=0).cpu().numpy()
                    sm = None
                    if st_list[0]["sink_mass"] is not None:
                        has_sink = True
                        sm = torch.stack([s["sink_mass"].squeeze(0) for s in st_list], dim=0).cpu().numpy()

                    if cname == "intact_exact":
                        for b in stat_buckets:
                            bm = ext_masks[b][d]
                            k_tok = int(bm.sum())
                            if k_tok > 0:
                                cnt_bucket[b] += k_tok
                                sum_dist_mass[b] += dm[:, :, bm].sum(axis=-1)
                                sum_max_dist_w[b] += mw[:, :, bm].sum(axis=-1)
                                if sm is not None:
                                    sum_sink_mass[b] += sm[:, :, bm].sum(axis=-1)

                    if cname in sweep_dist_mass:
                        nv_slice = n_vault if n_vault > 0 else 3
                        for b in stat_buckets:
                            bm = ext_masks[b][d]
                            if bm.any():
                                sweep_dist_mass[cname][b].append(float(dm[:, :nv_slice, bm].mean()))

    parity_max_diff = float(np.abs(cond_losses["intact_native"].mean(axis=1) - cond_losses["intact_exact"].mean(axis=1)).max())

    # Summarize D2a per-layer/head attention mass
    nv_idx = n_vault if n_vault > 0 else 3
    mass_summary: Dict[str, Any] = {"n_layers": n_layers, "n_heads": n_heads, "n_vault_heads": int(n_vault), "buckets": {}}
    for b in stat_buckets:
        denom = max(1, cnt_bucket[b])
        mean_dm = sum_dist_mass[b] / denom
        mean_mw = sum_max_dist_w[b] / denom
        b_out: Dict[str, Any] = {
            "total_tokens": int(cnt_bucket[b]),
            "vault_0_3_mean_dist_mass": round(float(mean_dm[:, :nv_idx].mean()), 5),
            "nonvault_3_12_mean_dist_mass": round(float(mean_dm[:, nv_idx:].mean()), 5),
            "all_heads_mean_dist_mass": round(float(mean_dm.mean()), 5),
            "vault_0_3_mean_max_dist_w": round(float(mean_mw[:, :nv_idx].mean()), 5),
            "nonvault_3_12_mean_max_dist_w": round(float(mean_mw[:, nv_idx:].mean()), 5),
            "per_layer_vault_dist_mass": [round(float(v), 5) for v in mean_dm[:, :nv_idx].mean(axis=1).tolist()],
            "per_layer_nonvault_dist_mass": [round(float(v), 5) for v in mean_dm[:, nv_idx:].mean(axis=1).tolist()],
            "per_head_layer_avg_dist_mass": [round(float(v), 5) for v in mean_dm.mean(axis=0).tolist()],
            "dist_mass_12x12": [[round(float(x), 5) for x in row] for row in mean_dm.tolist()],
        }
        if has_sink:
            mean_sm = sum_sink_mass[b] / denom
            b_out["vault_0_3_mean_sink_mass"] = round(float(mean_sm[:, :nv_idx].mean()), 5)
            b_out["nonvault_3_12_mean_sink_mass"] = round(float(mean_sm[:, nv_idx:].mean()), 5)
        mass_summary["buckets"][b] = b_out

    # Summarize D2b head-selective & bias-sweep losses
    intact_ref = cond_losses["intact_native"]
    buckets_loss: Dict[str, Any] = {}
    for bname, bmask in ext_masks.items():
        per_doc: Dict[str, np.ndarray] = {}
        tok_means: Dict[str, Optional[float]] = {}
        total_cnt = int(bmask.sum())
        for cname, mat in cond_losses.items():
            tok_means[cname] = round(float(mat[bmask].mean()), 5) if total_cnt > 0 else None
            dm_vec = np.full(n_docs, np.nan, dtype=np.float64)
            for d in range(n_docs):
                if bmask[d].any():
                    dm_vec[d] = float(mat[d, bmask[d]].mean())
            per_doc[cname] = dm_vec

        # Positive (masked - intact) means intact 16k HELPED; negative means intact 16k HURT (interference)!
        deltas_vs_intact: Dict[str, Any] = {}
        for cname in cond_losses:
            if cname == "intact_native":
                continue
            deltas_vs_intact[f"{cname}_minus_intact"] = _paired_summary(per_doc[cname] - per_doc["intact_native"])

        # Compute exact fraction of mask_all_heads effect captured by mask_vault_only vs mask_nonvault_only
        d_all = per_doc["mask_all_heads"] - per_doc["intact_native"]
        d_v = per_doc["mask_vault_only"] - per_doc["intact_native"]
        d_nv = per_doc["mask_nonvault_only"] - per_doc["intact_native"]
        eff_all = float(np.nanmean(d_all)) if np.isfinite(d_all).any() else 0.0
        eff_v = float(np.nanmean(d_v)) if np.isfinite(d_v).any() else 0.0
        eff_nv = float(np.nanmean(d_nv)) if np.isfinite(d_nv).any() else 0.0
        buckets_loss[bname] = {
            "total_tokens": total_cnt,
            "token_weighted_nll": tok_means,
            "paired_vs_intact": deltas_vs_intact,
            "vault_share_of_mask_all": round(eff_v / eff_all, 4) if abs(eff_all) > 1e-6 else None,
            "nonvault_share_of_mask_all": round(eff_nv / eff_all, 4) if abs(eff_all) > 1e-6 else None,
            "per_doc_intact": [round(float(x), 6) if np.isfinite(x) else None for x in per_doc["intact_native"].tolist()],
            "per_doc_mask_all": [round(float(x), 6) if np.isfinite(x) else None for x in per_doc["mask_all_heads"].tolist()],
            "per_doc_mask_vault": [round(float(x), 6) if np.isfinite(x) else None for x in per_doc["mask_vault_only"].tolist()],
            "per_doc_mask_nonvault": [round(float(x), 6) if np.isfinite(x) else None for x in per_doc["mask_nonvault_only"].tolist()],
        }

    sweep_mass_summary = {
        cname: {b: round(float(np.mean(vals)), 5) if vals else None for b, vals in bdict.items()}
        for cname, bdict in sweep_dist_mass.items()
    }

    return {
        "n_docs": int(n_docs),
        "seq_len": seq_len,
        "local_start": local_start,
        "target_len": target_len,
        "parity_check": {
            "max_doc_mean_diff_nats": round(parity_max_diff, 6),
            "passed": bool(parity_max_diff < 5e-3),
        },
        "d2a_attention_mass": mass_summary,
        "d2b_interventions": buckets_loss,
        "d2b_vault_bias_sweep_dist_mass": sweep_mass_summary,
    }


def compute_cross_model_comparisons(d1a_models: Dict[str, Any], horizon_key: str = "T16384") -> Dict[str, Any]:
    """Compute exact 64-doc clustered paired t-tests & exact McNemar tests across key model pairs."""
    pairs = [
        ("split_ema2_rolesplit_qk_60_4_vault_mscale_s0", "standard_rope_static_yarn_s0"),
        ("split_ema2_rolesplit_qk_60_4_vault_mscale_s0", "static_hetero_dekker_qk_60_4_vault_mscale_s0"),
        ("split_ema2_rolesplit_qk_60_4_vault_mscale_s0", "split_ema2_rolesplit_60_4_s0"),
        ("split_ema2_rolesplit_qk_60_4_vault_mscale_s0", "split_ema2_rolesplit_qk_sink_60_4_vault_mscale_s0"),
        ("split_ema2_rolesplit_qk_60_4_s0", "split_ema2_rolesplit_60_4_s0"),
        ("split_ema2_rolesplit_qk_60_4_s0", "static_hetero_dekker_qk_60_4_s0"),
    ]
    out: Dict[str, Any] = {}
    for ma, mb in pairs:
        if ma not in d1a_models or mb not in d1a_models:
            continue
        ra = d1a_models[ma][horizon_key]["raw_trials"]
        rb = d1a_models[mb][horizon_key]["raw_trials"]
        doc_ids = np.array(ra["doc_idx"], dtype=np.int64)
        sa_a, sb_a = np.array(ra["s_a"]), np.array(ra["s_b"])
        sa_b, sb_b = np.array(rb["s_a"]), np.array(rb["s_b"])
        da = 0.5 * (sa_a - sb_a)
        db = 0.5 * (sa_b - sb_b)
        raw_both_a = (sa_a > 0.0) & (sb_a < 0.0)
        raw_both_b = (sa_b > 0.0) & (sb_b < 0.0)

        s0n_a, s0n_b = np.array(ra["s_0_neutral"]), np.array(rb["s_0_neutral"])
        cal_n_both_a = ((sa_a - s0n_a) > 0.0) & ((sb_a - s0n_a) < 0.0)
        cal_n_both_b = ((sa_b - s0n_b) > 0.0) & ((sb_b - s0n_b) < 0.0)

        s0nb_a, s0nb_b = np.array(ra["s_0_nobind"]), np.array(rb["s_0_nobind"])
        cal_nb_both_a = ((sa_a - s0nb_a) > 0.0) & ((sb_a - s0nb_a) < 0.0)
        cal_nb_both_b = ((sa_b - s0nb_b) > 0.0) & ((sb_b - s0nb_b) < 0.0)

        out[f"{ma}__vs__{mb}"] = {
            "delta_cf_diff_trial": _paired_summary(da - db),
            "delta_cf_diff_doc_clustered": _clustered_summary(da - db, doc_ids),
            "mcnemar_raw_both_way": _exact_mcnemar(raw_both_a, raw_both_b),
            "mcnemar_cal_neutral_both_way": _exact_mcnemar(cal_n_both_a, cal_n_both_b),
            "mcnemar_cal_nobind_both_way": _exact_mcnemar(cal_nb_both_a, cal_nb_both_b),
        }
    return out


# ---------------------------------------------------------------------------
# Modal App & 1x H100 Diagnostic Runner
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False


if HAS_MODAL:
    app = modal.App("state-gated-rope-v067-diagnostics")
    fw_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=False)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.5.0", "triton>=3.0.0", "numpy", "scipy", "tiktoken>=0.7")
        .add_local_python_source("state_gated_rope")
        .add_local_file(str(_REPO_DIR / "bpe_124m.py"), "/root/bpe_124m.py")
        .add_local_file(str(_REPO_DIR / "modal_fineweb_124m.py"), "/root/modal_fineweb_124m.py")
        .add_local_file(str(_REPO_DIR / "modal_decisive_closure.py"), "/root/modal_decisive_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_reviewer2_v04_closure.py"), "/root/modal_reviewer2_v04_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_v064_closure.py"), "/root/modal_v064_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_v066_closure.py"), "/root/modal_v066_closure.py")
    )

    def _load_124m_ckpt(path: Path, arm: str, device: str = "cuda") -> CausalBPETransformer:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ScaleLMConfig(**ck["cfg"]) if "cfg" in ck and isinstance(ck["cfg"], dict) else ScaleLMConfig()
        m = CausalBPETransformer(cfg, arm=arm)
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.to(device).eval()

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=1800, scaledown_window=2)
    def run_v067_diagnostics_h100() -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        import tiktoken

        t0 = time.time()
        fw_vol.reload()
        base = Path("/fw_cache/fineweb_edu_gpt2")
        ckpt_dir = Path("/fw_cache/checkpoints")
        docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
        mask_bundle = build_prefix_utilization_masks(docs_16k, target_len=1024, local_len=1024, top_k_common=200)
        enc = tiktoken.get_encoding("gpt2")

        suite = build_clean_counterfactual_suite(
            docs_16k, enc, horizons=(1024, 2048, 4096, 8192, 16384), n_pairs=128, fact_offset=128
        )
        print(
            f"[v0.6.7] Built clean CF suite: {suite['n_pairs']} pairs, "
            f"{suite['full_filler_clean_pairs']}/{suite['n_pairs']} 100% full-16k-filler clean.",
            flush=True,
        )

        # ---- D1a + D1b: Counterfactual Calibration + Entity-Binding ----
        d1a_specs: List[Tuple[str, str, str, Optional[str], bool]] = [
            ("standard_rope_s0", "standard_rope", "standard_rope_124m_7630steps_s0.pt", None, False),
            ("standard_rope_static_yarn_s0", "standard_rope", "standard_rope_124m_7630steps_s0.pt", "yarn", True),
            ("fox_dekker_scalar_s0", "fox_dekker_scalar", "fox_dekker_scalar_124m_7630steps_s0.pt", None, True),
            ("static_hetero_dekker_60_4_s0", "static_hetero_dekker_60_4", "static_hetero_dekker_60_4_124m_7630steps_s0.pt", None, False),
            ("static_hetero_dekker_qk_60_4_s0", "static_hetero_dekker_qk_60_4", "static_hetero_dekker_qk_60_4_124m_7630steps_s0.pt", None, False),
            ("static_hetero_dekker_qk_60_4_vault_mscale_s0", "static_hetero_dekker_qk_60_4", "static_hetero_dekker_qk_60_4_124m_7630steps_s0.pt", "vault_mscale", True),
            ("split_ema2_rolesplit_60_4_s0", "split_ema2_rolesplit_60_4", "split_ema2_rolesplit_60_4_124m_7630steps_s0.pt", None, False),
            ("split_ema2_rolesplit_qk_60_4_s0", "split_ema2_rolesplit_qk_60_4", "split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt", None, True),
            ("split_ema2_rolesplit_qk_60_4_vault_mscale_s0", "split_ema2_rolesplit_qk_60_4", "split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt", "vault_mscale", True),
            ("split_ema2_rolesplit_qk_sink_60_4_s0", "split_ema2_rolesplit_qk_sink_60_4", "split_ema2_rolesplit_qk_sink_60_4_124m_7630steps_s0.pt", None, False),
            ("split_ema2_rolesplit_qk_sink_60_4_vault_mscale_s0", "split_ema2_rolesplit_qk_sink_60_4", "split_ema2_rolesplit_qk_sink_60_4_124m_7630steps_s0.pt", "vault_mscale", True),
        ]

        d1a_results: Dict[str, Any] = {}
        d1b_results: Dict[str, Any] = {}
        d1c_result: Optional[Dict[str, Any]] = None

        print(f"[D1] Running D1a ({len(d1a_specs)} models) + D1b (6 models) + D1c (FP32 masked sanity)...", flush=True)
        for label, arm, fname, mode, run_d1b in d1a_specs:
            p = ckpt_dir / fname
            if not p.exists():
                print(f"  [WARN] Missing checkpoint {fname}", flush=True)
                continue
            m = _load_124m_ckpt(p, arm, "cuda")
            if mode == "yarn":
                m.set_rope_scaling("yarn", orig_max_len=1024)
            elif mode == "vault_mscale":
                m.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)

            r_a = evaluate_d1a_calibrated(m, docs_16k, suite, device="cuda", use_bf16=True)
            d1a_results[label] = r_a
            t16 = r_a["T16384"]
            print(
                f"  [D1a] {label:48s} | 16k Δ={t16['delta_cf_doc_clustered']['mean']:+.4f} "
                f"(p_cl={t16['delta_cf_doc_clustered']['p_two_sided']:.2e}) | "
                f"raw={t16['raw_side_acc']*100:5.1f}% ({t16['raw_both_way_hits']:3d}/128) | "
                f"cal_neut={t16['cal_neutral']['side_acc']*100:5.1f}% ({t16['cal_neutral']['both_way_hits']:3d}/128) | "
                f"cal_nobind={t16['cal_nobind']['side_acc']*100:5.1f}% ({t16['cal_nobind']['both_way_hits']:3d}/128)",
                flush=True,
            )

            if run_d1b:
                r_b = evaluate_d1b_entity_binding(m, docs_16k, suite, device="cuda", use_bf16=True)
                d1b_results[label] = r_b
                bm16 = r_b["bind_matched_cue"]["T16384"]
                bp16 = r_b["bind_paraphrased_cue"]["T16384"]
                bm1 = r_b["bind_matched_cue"]["T1024"]
                bp1 = r_b["bind_paraphrased_cue"]["T1024"]
                print(
                    f"  [D1b] {label:48s} | 1k bind Δ={bm1['delta_cf_doc_clustered']['mean']:+.3f} "
                    f"para Δ={bp1['delta_cf_doc_clustered']['mean']:+.3f} | "
                    f"16k bind Δ={bm16['delta_cf_doc_clustered']['mean']:+.4f} "
                    f"(cal={bm16['cal_neutral']['both_way_hits']}/128) "
                    f"para Δ={bp16['delta_cf_doc_clustered']['mean']:+.4f} "
                    f"(cal={bp16['cal_neutral']['both_way_hits']}/128)",
                    flush=True,
                )

            if label == "split_ema2_rolesplit_qk_60_4_vault_mscale_s0":
                print("  [D1c] Running 4-way FP32/bf16 x raw/rebased masked sanity (n=64 unique docs, T=16384)...", flush=True)
                d1c_result = evaluate_d1c_fp32_masked_sanity(m, docs_16k, suite, n_check=64, device="cuda")
                print(f"  [D1c] Result: {json.dumps(d1c_result['modes'])}", flush=True)

            del m
            torch.cuda.empty_cache()

        cross_16k = compute_cross_model_comparisons(d1a_results, horizon_key="T16384")
        cross_8k = compute_cross_model_comparisons(d1a_results, horizon_key="T8192")
        cross_4k = compute_cross_model_comparisons(d1a_results, horizon_key="T4096")

        # ---- D2: Direct Vault Attention-Mass Audit & Head-Selective Causal Masking ----
        d2_specs: List[Tuple[str, str, str, Optional[str], bool]] = [
            ("split_ema2_rolesplit_qk_60_4_s0", "split_ema2_rolesplit_qk_60_4", "split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt", None, True),
            ("split_ema2_rolesplit_qk_60_4_vault_mscale_s0", "split_ema2_rolesplit_qk_60_4", "split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt", "vault_mscale", True),
            ("split_ema2_rolesplit_qk_sink_60_4_vault_mscale_s0", "split_ema2_rolesplit_qk_sink_60_4", "split_ema2_rolesplit_qk_sink_60_4_124m_7630steps_s0.pt", "vault_mscale", False),
            ("split_ema2_rolesplit_60_4_s0", "split_ema2_rolesplit_60_4", "split_ema2_rolesplit_60_4_124m_7630steps_s0.pt", None, False),
            ("static_hetero_dekker_qk_60_4_vault_mscale_s0", "static_hetero_dekker_qk_60_4", "static_hetero_dekker_qk_60_4_124m_7630steps_s0.pt", "vault_mscale", False),
            ("fox_dekker_scalar_s0", "fox_dekker_scalar", "fox_dekker_scalar_124m_7630steps_s0.pt", None, False),
        ]

        d2_results: Dict[str, Any] = {}
        print(f"[D2] Running direct vault attention-mass audit & head-selective masking ({len(d2_specs)} models)...", flush=True)
        for label, arm, fname, mode, run_sweep in d2_specs:
            p = ckpt_dir / fname
            if not p.exists():
                continue
            m = _load_124m_ckpt(p, arm, "cuda")
            if mode == "vault_mscale":
                m.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)

            r_d2 = evaluate_d2_vault_audit(m, docs_16k, mask_bundle, run_vault_bias_sweep=run_sweep, device="cuda", use_bf16=True)
            d2_results[label] = r_d2
            mb_all = r_d2["d2a_attention_mass"]["buckets"]["all_target"]
            mb_bi = r_d2["d2a_attention_mass"]["buckets"]["distant_only_bigram"]
            mb_nb = r_d2["d2a_attention_mass"]["buckets"]["non_bigram_complement"]
            lb_bi = r_d2["d2b_interventions"]["distant_only_bigram"]
            lb_nb = r_d2["d2b_interventions"]["non_bigram_complement"]
            lb_all = r_d2["d2b_interventions"]["all_target"]
            print(
                f"  [D2] {label:48s} | parity={r_d2['parity_check']['max_doc_mean_diff_nats']:.5f} | "
                f"dist_mass(v/nv): all={mb_all['vault_0_3_mean_dist_mass']:.3f}/{mb_all['nonvault_3_12_mean_dist_mass']:.3f} "
                f"bi={mb_bi['vault_0_3_mean_dist_mass']:.3f} nb={mb_nb['vault_0_3_mean_dist_mass']:.3f} | "
                f"all(mAll/mV/mNV)={lb_all['paired_vs_intact']['mask_all_heads_minus_intact']['mean']:+.4f}/"
                f"{lb_all['paired_vs_intact']['mask_vault_only_minus_intact']['mean']:+.4f}/"
                f"{lb_all['paired_vs_intact']['mask_nonvault_only_minus_intact']['mean']:+.4f} | "
                f"bi(mAll/mV/mNV)={lb_bi['paired_vs_intact']['mask_all_heads_minus_intact']['mean']:+.4f}/"
                f"{lb_bi['paired_vs_intact']['mask_vault_only_minus_intact']['mean']:+.4f}/"
                f"{lb_bi['paired_vs_intact']['mask_nonvault_only_minus_intact']['mean']:+.4f} | "
                f"nb(mAll/mV/mNV)={lb_nb['paired_vs_intact']['mask_all_heads_minus_intact']['mean']:+.4f}/"
                f"{lb_nb['paired_vs_intact']['mask_vault_only_minus_intact']['mean']:+.4f}/"
                f"{lb_nb['paired_vs_intact']['mask_nonvault_only_minus_intact']['mean']:+.4f}",
                flush=True,
            )
            del m
            torch.cuda.empty_cache()

        wall = round(time.time() - t0, 2)
        est_usd = round(wall * H100_RATE_PER_SEC, 3)
        print(f"[v0.6.7] Completed in {wall}s (~${est_usd}).", flush=True)

        d1_payload = {
            "wall_sec": wall,
            "estimated_usd": est_usd,
            "suite_meta": {
                "n_pairs": suite["n_pairs"],
                "n_docs": suite["n_docs"],
                "full_filler_clean_pairs": suite["full_filler_clean_pairs"],
                "horizons": suite["horizons"],
                "fact_offset": suite["fact_offset"],
            },
            "d1a_calibrated_single_fact": d1a_results,
            "d1a_cross_model_comparisons": {
                "T16384": cross_16k,
                "T8192": cross_8k,
                "T4096": cross_4k,
            },
            "d1b_two_entity_binding": d1b_results,
            "d1c_fp32_masked_sanity": d1c_result,
        }
        d2_payload = {
            "wall_sec": wall,
            "estimated_usd": est_usd,
            "bucket_token_counts": mask_bundle["bucket_token_counts"],
            "models": d2_results,
        }

        vol_dir = Path("/fw_cache/v067_results")
        vol_dir.mkdir(parents=True, exist_ok=True)
        (vol_dir / "v067_counterfactual_calibration.json").write_text(json.dumps(d1_payload, indent=2))
        (vol_dir / "v067_vault_attention_audit.json").write_text(json.dumps(d2_payload, indent=2))
        fw_vol.commit()
        return {"d1": d1_payload, "d2": d2_payload}

    @app.function(
        image=image,
        gpu="H100",
        volumes={"/fw_cache": fw_vol},
        timeout=600,
    )
    def run_v0610_d1c_cumsum_fix_h100() -> Dict[str, Any]:
        """Fast (~$0.10) H100 verification of independent local cumsum fix for D1c (resolving the ~3e-4 residual)."""
        import tiktoken

        t0 = time.time()
        fw_vol.reload()
        enc = tiktoken.get_encoding("gpt2")
        docs_16k = np.load(Path("/fw_cache/fineweb_edu_gpt2/val_single_doc_16k_n64.npy"))
        suite = build_clean_counterfactual_suite(docs_16k, enc, horizons=(1024, 2048, 4096, 8192, 16384), n_pairs=128, fact_offset=128)
        ckpt_dir = Path("/fw_cache/checkpoints")
        p = ckpt_dir / "split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt"
        m = _load_124m_ckpt(p, "split_ema2_rolesplit_qk_60_4", "cuda")
        m.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
        d1c_res = evaluate_d1c_fp32_masked_sanity(m, docs_16k, suite, n_check=64, device="cuda")
        wall = round(time.time() - t0, 2)
        est_usd = round(wall * H100_RATE_PER_SEC, 4)
        print(f"[v0.6.10 D1c Cumsum-Fix] Done in {wall}s (~${est_usd}): {json.dumps(d1c_res['modes'])}", flush=True)
        return {
            "experiment": "v0610_d1c_independent_local_cumsum",
            "wall_sec": wall,
            "estimated_usd": est_usd,
            "d1c_fp32_masked_sanity": d1c_res,
        }

    @app.local_entrypoint()
    def main(d1c_only: bool = False) -> None:
        res_dir = _REPO_DIR / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        if d1c_only:
            out = run_v0610_d1c_cumsum_fix_h100.remote()
            p = res_dir / "v0610_d1c_independent_cumsum.json"
            p.write_text(json.dumps(out, indent=2) + "\n")
            print(f"Saved {p} ({p.stat().st_size:,} bytes)")
            return
        out = run_v067_diagnostics_h100.remote()
        p1 = res_dir / "v067_counterfactual_calibration.json"
        p2 = res_dir / "v067_vault_attention_audit.json"
        p1.write_text(json.dumps(out["d1"], indent=2))
        p2.write_text(json.dumps(out["d2"], indent=2))
        print(f"Saved {p1} ({p1.stat().st_size:,} bytes)")
        print(f"Saved {p2} ({p2.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# Local CPU Smoke Test ($0) — Strict Parity & Invariant Verification
# ---------------------------------------------------------------------------


def run_local_smoke() -> None:
    import tiktoken

    print("[v0.6.7 Local Smoke] Exercising D1a, D1b, D1c, D2a, D2b on CPU...", flush=True)
    torch.manual_seed(2026067)
    enc = tiktoken.get_encoding("gpt2")
    # Build 4 synthetic docs of length 257 avoiding candidate tokens so suite is 100% clean
    rng = np.random.default_rng(7)
    docs_small = rng.integers(100, 900, size=(4, 257), dtype=np.int64)
    suite = build_clean_counterfactual_suite(docs_small, enc, horizons=(128, 256), n_pairs=8, fact_offset=16)
    assert suite["full_filler_clean_pairs"] == 8

    cfg = ScaleLMConfig(vocab_size=50304, d_model=128, n_heads=4, n_layers=2, base_d_ff=256, d_gate_ema=16, d_gate_gram=4)
    # Use small vocab for fast CPU logits? Wait: suite uses GPT-2 token IDs (<50304), so test tiny 2L model with real vocab!
    # Keep tiny docs/pairs so CPU matmul is instant (~1s)
    m_qk = CausalBPETransformer(cfg, arm="split_ema2_rolesplit_qk_60_4").eval()
    m_qk.set_vault_mscale(True, orig_max_len=64, coeff=0.1)

    # 1. Verify D1a + D1b
    r1a = evaluate_d1a_calibrated(m_qk, docs_small, suite, device="cpu", use_bf16=False)
    assert "T256" in r1a and "cal_neutral" in r1a["T256"] and "cal_nobind" in r1a["T256"]
    r1b = evaluate_d1b_entity_binding(m_qk, docs_small, suite, device="cpu", use_bf16=False)
    assert "bind_matched_cue" in r1b and "bind_paraphrased_cue" in r1b

    # 2. Verify D1c fp32_reset_ema_and_clock achieves < 1e-6 exact zero leakage!
    r1c = evaluate_d1c_fp32_masked_sanity(m_qk, docs_small, suite, n_check=4, device="cpu")
    print("  D1c CPU modes:", r1c["modes"])
    assert r1c["modes"]["fp32_reset_ema_and_clock"]["max_abs_delta_cf"] < 1e-6, r1c["modes"]["fp32_reset_ema_and_clock"]

    # 3. Verify D2a + D2b parity (< 1e-4 in fp32) on both QK-only and Sink/Consult!
    mask_b = build_prefix_utilization_masks(docs_small, target_len=32, local_len=32, top_k_common=20)
    r2_qk = evaluate_d2_vault_audit(m_qk, docs_small, mask_b, run_vault_bias_sweep=True, device="cpu", use_bf16=False)
    print("  D2 QK parity:", r2_qk["parity_check"])
    assert r2_qk["parity_check"]["max_doc_mean_diff_nats"] < 1e-4, r2_qk["parity_check"]

    m_sink = CausalBPETransformer(cfg, arm="split_ema2_rolesplit_qk_sink_60_4").eval()
    r2_sink = evaluate_d2_vault_audit(m_sink, docs_small, mask_b, run_vault_bias_sweep=False, device="cpu", use_bf16=False)
    print("  D2 Sink parity:", r2_sink["parity_check"])
    assert r2_sink["parity_check"]["max_doc_mean_diff_nats"] < 1e-4, r2_sink["parity_check"]
    assert "vault_0_3_mean_sink_mass" in r2_sink["d2a_attention_mass"]["buckets"]["all_target"]

    # 4. Verify exact McNemar & clustered summary math
    mc = _exact_mcnemar(np.array([1, 1, 1, 1, 1, 1, 0, 0]), np.array([1, 1, 1, 1, 0, 0, 0, 0]))
    assert abs(mc["p_exact_two_sided"] - 0.5) < 1e-9, mc
    print("[v0.6.7 Local Smoke] ALL CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()
    if args.local_smoke:
        run_local_smoke()
    else:
        print("Run with --local-smoke for CPU verification or `modal run modal_v067_diagnostics.py` for H100.")
