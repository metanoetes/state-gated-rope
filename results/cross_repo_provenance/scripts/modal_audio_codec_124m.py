"""Phase 1 Turnkey Modal H100 Runner — 5-Arm 124M 1D Audio Codec LM (`kyutai/mimi` RVQ-0).

Implements `PREREG_AUDIO_CODEC_124M.md` verbatim:
  - Prepares `anilkeshwani/mls-mimi-srvq_0` chapter-ordered shards (`~545M` train, official val/test,
    word-onset alignment mask, single-chapter index) on cheap Modal CPU once into a persistent Volume.
  - Trains 5 strictly parameter-matched `~124.8M` GQA arms (`standard_rope`, `cd_rope_causal`,
    `fox_dekker_scalar`, `helical_gqa_v21`, `helical_gqa_v21_deadzone`) in parallel on 1x H100 each
    (`500M` fresh tokens, `T_train = 1024`, `bf16` + `torch.compile`, hard cap `<= $12.00` total).
  - Evaluates all locked kill gates: G-B1 (MLS test NLL), G-B2 (VoiceBank 0.5x/1.5x & noisy-pause
    degradation + rate-invariant clock), G-B3a (unprobed 8k-16k single-chapter audiobook extrapolation),
    G-B3b (100%-frozen-clock early-utterance recall + zero-probe delayed echo recall), plus word-onset
    clock lift and H100 throughput.

Usage:
  # 1. Local CPU smoke test (all 5 arms end-to-end, $0, ~15s):
  OMP_NUM_THREADS=1 PYTHONPATH=. python3 modal_audio_codec_124m.py --local-smoke

  # 2. Tiny H100 smoke sanity check (~$0.25 total, verifies Triton + torch.compile + Modal volume):
  modal run modal_audio_codec_124m.py --mode smoke

  # 3. Full pre-registered 5-arm 124M / 500M-token pilot (~$8-$10, hard cap <= $12.00):
  modal run modal_audio_codec_124m.py --mode pilot
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from helical_mrope.audio_codec_lm import (
    AUDIO_CLOCK_PARAM_NAMES,
    AudioCodecLMConfig,
    AudioCodecTransformer,
    HelicalAudioGQA,
    VALID_AUDIO_ARMS,
    freeze_audio_clock_parameters,
)

H100_RATE_PER_SEC = 4.29 / 3600.0  # Modal H100 ~$4.29/hr
EOT_TOKEN = 2048
CUE_TOKEN = 2049
MIMI_VOCAB = 2048
PADDED_VOCAB = 2064  # 16-aligned TensorCore vocab


# ---------------------------------------------------------------------------
# 1. Deterministic Evaluation Suite (G-B1, G-B2, G-B3a, G-B3b, Echo, Word-Lift)
# ---------------------------------------------------------------------------


def _amp_ctx(device: str, use_bf16: bool):
    if use_bf16 and device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate_id_test_nll(
    model: AudioCodecTransformer,
    test_tokens: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: str,
    use_bf16: bool,
    max_windows: int = 640,
) -> Dict[str, float]:
    """Gate G-B1: deterministic non-overlapping NLL & PPL on held-out MLS test at `T_train`."""
    model.eval()
    n_win = min(max_windows, (len(test_tokens) - 1) // seq_len)
    assert n_win >= 1
    tot_nll = 0.0
    tot_tok = 0
    for s in range(0, n_win, batch_size):
        e = min(n_win, s + batch_size)
        xs = np.stack([test_tokens[i * seq_len : (i + 1) * seq_len] for i in range(s, e)]).astype(np.int64)
        ys = np.stack([test_tokens[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(s, e)]).astype(np.int64)
        xt, yt = torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)
        with _amp_ctx(device, use_bf16):
            _, loss, _ = model(xt, targets=yt)
        assert loss is not None
        n = int(yt.numel())
        tot_nll += float(loss.item()) * n
        tot_tok += n
    mean_nll = tot_nll / max(1, tot_tok)
    return {
        "n_windows": int(n_win),
        "nll_nats": round(mean_nll, 5),
        "ppl": round(math.exp(min(20.0, mean_nll)), 3),
    }


@torch.no_grad()
def evaluate_voicebank_ood_invariance(
    model: AudioCodecTransformer,
    vb_bundle: Dict[str, np.ndarray],
    seq_len: int,
    device: str,
    use_bf16: bool,
) -> Dict[str, Any]:
    """Gate G-B2: Zero-shot VoiceBank-DEMAND speaking-rate (0.5x/1.5x) & noisy-pause invariance."""
    model.eval()
    conds = ("clean_1.0x", "clean_0.5x", "clean_1.5x", "clean_pause2s", "noisy_pause2s")
    out: Dict[str, Any] = {}

    for cond in conds:
        toks = vb_bundle[f"{cond}_tokens"].astype(np.int64)
        smask = vb_bundle[f"{cond}_speech_mask"].astype(np.uint8)
        L = len(toks)
        win = min(seq_len, L - 1)
        # Partition full stream into non-overlapping `win`-length chunks (+ tail chunk if >= 64 toks)
        starts = list(range(0, L - 1, win))
        if len(starts) > 1 and (L - 1 - starts[-1]) < 64:
            starts.pop()

        all_nll_sum, all_cnt = 0.0, 0
        sp_nll_sum, sp_cnt = 0.0, 0
        tr_nll_sum, tr_cnt = 0.0, 0
        onset_nll_sum, onset_cnt = 0.0, 0

        # Accumulate exact total clock advance across the entire 120-utterance stream
        n_layers = len(model.blocks)
        n_kv = model.cfg.n_kv_heads
        layer_clk_sum = np.zeros((n_layers, n_kv), dtype=np.float64)
        layer_sp_clk_sum = np.zeros((n_layers, n_kv), dtype=np.float64)
        layer_pause_clk_sum = np.zeros((n_layers, n_kv), dtype=np.float64)

        for st in starts:
            en = min(L - 1, st + win)
            x_np = toks[st:en]
            y_np = toks[st + 1 : en + 1]
            m_y = smask[st + 1 : en + 1]  # speech mask aligned to target token y_t
            m_x = smask[st:en]
            # Pause-exit onset: first 16 speech frames after a pause (m_y == 1 within 16 steps of m == 0)
            onset_m = np.zeros(len(m_y), dtype=np.bool_)
            countdown = 0
            for i in range(len(m_y)):
                if m_x[i] == 0:
                    countdown = 16
                elif countdown > 0 and m_y[i] == 1:
                    onset_m[i] = True
                    countdown -= 1

            xt = torch.from_numpy(x_np).unsqueeze(0).to(device)
            yt = torch.from_numpy(y_np).unsqueeze(0).to(device)
            with _amp_ctx(device, use_bf16):
                logits, _, diags = model(xt, targets=yt, return_diagnostics=True)
                tok_nll = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yt.view(-1), reduction="none").cpu().numpy()

            # Skip cold-start first 16 tokens of each window when computing NLL
            valid = np.ones(len(tok_nll), dtype=np.bool_)
            valid[: min(16, len(tok_nll) // 4)] = False

            all_nll_sum += float(tok_nll[valid].sum())
            all_cnt += int(valid.sum())

            sp_v = valid & (m_y == 1)
            sp_nll_sum += float(tok_nll[sp_v].sum())
            sp_cnt += int(sp_v.sum())

            tr_v = sp_v & (y_np != x_np)
            tr_nll_sum += float(tok_nll[tr_v].sum())
            tr_cnt += int(tr_v.sum())

            on_v = valid & onset_m
            onset_nll_sum += float(tok_nll[on_v].sum())
            onset_cnt += int(on_v.sum())

            if diags:
                sp_x_t = (m_x == 1)
                pa_x_t = (m_x == 0)
                for li, d in enumerate(diags):
                    if d is None or "g" not in d:
                        continue
                    g_np = d["g"][0].float().cpu().numpy()  # (H_kv, T_chunk)
                    layer_clk_sum[li] += g_np.sum(axis=-1)
                    if sp_x_t.any():
                        layer_sp_clk_sum[li] += g_np[:, sp_x_t].sum(axis=-1)
                    if pa_x_t.any():
                        layer_pause_clk_sum[li] += g_np[:, pa_x_t].sum(axis=-1)

        out[cond] = {
            "n_tokens": int(L),
            "nll_all": round(all_nll_sum / max(1, all_cnt), 5),
            "nll_speech": round(sp_nll_sum / max(1, sp_cnt), 5),
            "nll_speech_transition": round(tr_nll_sum / max(1, tr_cnt), 5),
            "nll_pause_onset": round(onset_nll_sum / max(1, onset_cnt), 5) if onset_cnt > 0 else None,
            "mean_vault_clock_total": round(float(layer_clk_sum[:, 0].mean()), 2),
            "mean_allgroups_clock_total": round(float(layer_clk_sum.mean()), 2),
            "mean_vault_clock_pause": round(float(layer_pause_clk_sum[:, 0].mean()), 2),
            "mean_vault_clock_speech": round(float(layer_sp_clk_sum[:, 0].mean()), 2),
        }

    base = out["clean_1.0x"]
    b_tr = base["nll_speech_transition"]
    b_all = base["nll_all"]
    b_clk_v = max(1e-6, base["mean_vault_clock_total"])
    b_clk_a = max(1e-6, base["mean_allgroups_clock_total"])
    deltas: Dict[str, Any] = {}
    for cond in ("clean_0.5x", "clean_1.5x", "clean_pause2s", "noisy_pause2s"):
        c = out[cond]
        deltas[cond] = {
            "delta_nll_speech_transition": round(c["nll_speech_transition"] - b_tr, 5),
            "delta_nll_all": round(c["nll_all"] - b_all, 5),
            "frame_ratio_vs_1x": round(c["n_tokens"] / max(1, base["n_tokens"]), 3),
            "vault_clock_ratio_vs_1x": round(c["mean_vault_clock_total"] / b_clk_v, 3),
            "allgroups_clock_ratio_vs_1x": round(c["mean_allgroups_clock_total"] / b_clk_a, 3),
        }
    deltas["mean_3cond_delta_transition"] = round(
        float(
            np.mean([
                deltas["clean_0.5x"]["delta_nll_speech_transition"],
                deltas["clean_1.5x"]["delta_nll_speech_transition"],
                deltas["noisy_pause2s"]["delta_nll_speech_transition"],
            ])
        ),
        5,
    )
    out["deltas_vs_clean_1.0x"] = deltas
    return out


@torch.no_grad()
def evaluate_single_chapter_extrapolation(
    model: AudioCodecTransformer,
    test_tokens: np.ndarray,
    test_chapters: List[Tuple[int, int]],
    seq_lengths: Sequence[int],
    device: str,
    use_bf16: bool,
    max_chapters_per_len: int = 24,
) -> Dict[str, Any]:
    """Gate G-B3a: Unprobed per-quarter NLL Q1..Q4 on real contiguous single-speaker audiobook chapters."""
    model.eval()
    results: Dict[str, Any] = {}
    ce_chunk = 2048

    for T in seq_lengths:
        eligible = [(s, e) for (s, e) in test_chapters if (e - s) >= (T + 1)]
        if not eligible:
            # Fallback to contiguous spans from test_tokens if tiny smoke mode
            n_fb = min(max_chapters_per_len, (len(test_tokens) - 1) // T)
            eligible = [(i * T, (i + 1) * T + 1) for i in range(n_fb)]
        eligible = eligible[:max_chapters_per_len]
        if not eligible:
            continue

        q_sums = np.zeros(4, dtype=np.float64)
        q_cnts = np.zeros(4, dtype=np.int64)
        q_len = T // 4
        eff_bs = 1 if T >= 8192 else (2 if T >= 4096 else 4)

        for ci in range(0, len(eligible), eff_bs):
            batch_ch = eligible[ci : ci + eff_bs]
            xs = np.stack([test_tokens[s : s + T] for (s, _) in batch_ch]).astype(np.int64)
            ys = np.stack([test_tokens[s + 1 : s + T + 1] for (s, _) in batch_ch]).astype(np.int64)
            xt, yt = torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)
            with _amp_ctx(device, use_bf16):
                h = model.tok_emb(xt)
                for blk in model.blocks:
                    h, _ = blk(h, return_diagnostics=False)
                h = model.final_norm(h)
                nll_parts: List[torch.Tensor] = []
                for t0 in range(0, T, ce_chunk):
                    t1 = min(T, t0 + ce_chunk)
                    lg = model.lm_head(h[:, t0:t1, :])
                    yc = yt[:, t0:t1]
                    nll_parts.append(
                        F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), yc.reshape(-1), reduction="none").view(len(batch_ch), t1 - t0)
                    )
                tok_nll = torch.cat(nll_parts, dim=1)
            for qi in range(4):
                s0 = qi * q_len
                s1 = T if qi == 3 else (qi + 1) * q_len
                sl = tok_nll[:, s0:s1]
                q_sums[qi] += float(sl.sum().item())
                q_cnts[qi] += int(sl.numel())

        q_means = [round(float(q_sums[i] / max(1, q_cnts[i])), 5) for i in range(4)]
        overall = round(float(q_sums.sum() / max(1, q_cnts.sum())), 5)
        results[f"T{T}"] = {
            "n_chapters": len(eligible),
            "overall_nll": overall,
            "quarter_nll": q_means,
            "q4_minus_q1": round(q_means[3] - q_means[0], 5),
        }
    return results


@torch.no_grad()
def evaluate_zero_probe_delayed_echo(
    model: AudioCodecTransformer,
    test_tokens: np.ndarray,
    seq_lengths: Sequence[int],
    n_trials: int,
    device: str,
    use_bf16: bool,
    phrase_len: int = 24,
    cue_prefix: int = 6,
) -> Dict[str, Any]:
    """Secondary 100%-unprobed early-utterance recall: repeat a real 24-token spoken phrase after T-48 filler."""
    model.eval()
    results: Dict[str, Any] = {}
    for T in seq_lengths:
        if len(test_tokens) < T + phrase_len + 64 or T < 3 * phrase_len:
            continue
        rng = np.random.default_rng(7000 + T)
        first_nlls, second_nlls, top1_hits = [], [], []
        max_pos = len(test_tokens) - T - phrase_len - 2
        eff_trials = min(n_trials, max(4, max_pos // 64))
        for _ in range(eff_trials):
            p_start = int(rng.integers(0, max(1, len(test_tokens) - phrase_len - 2)))
            f_start = int(rng.integers(0, max(1, len(test_tokens) - T - 2)))
            phrase = test_tokens[p_start : p_start + phrase_len].astype(np.int64)
            filler = test_tokens[f_start : f_start + (T - 2 * phrase_len)].astype(np.int64)
            seq = np.concatenate([phrase, filler, phrase])  # length T
            xt = torch.from_numpy(seq[:-1]).unsqueeze(0).to(device)
            yt = torch.from_numpy(seq[1:]).unsqueeze(0).to(device)
            with _amp_ctx(device, use_bf16):
                h = model.tok_emb(xt)
                for blk in model.blocks:
                    h, _ = blk(h, return_diagnostics=False)
                h = model.final_norm(h)
                # Compute logits ONLY on the first phrase and second phrase positions (fast, zero memory blowup!)
                h1 = h[:, cue_prefix - 1 : phrase_len - 1, :]
                y1 = yt[:, cue_prefix - 1 : phrase_len - 1]
                s2 = T - phrase_len + cue_prefix - 1
                e2 = T - 1
                h2 = h[:, s2:e2, :]
                y2 = yt[:, s2:e2]
                lg1 = model.lm_head(h1).float()
                lg2 = model.lm_head(h2).float()
            nll1 = float(F.cross_entropy(lg1.view(-1, lg1.size(-1)), y1.view(-1)).item())
            nll2 = float(F.cross_entropy(lg2.view(-1, lg2.size(-1)), y2.view(-1)).item())
            hit2 = float((lg2.argmax(dim=-1) == y2).float().mean().item())
            first_nlls.append(nll1)
            second_nlls.append(nll2)
            top1_hits.append(hit2)
        m1, m2 = float(np.mean(first_nlls)), float(np.mean(second_nlls))
        results[f"T{T}"] = {
            "n_trials": eff_trials,
            "first_nll": round(m1, 4),
            "echo_nll": round(m2, 4),
            "echo_nll_gain": round(m1 - m2, 4),
            "echo_top1_acc": round(float(np.mean(top1_hits)), 4),
        }
    return results


@torch.no_grad()
def evaluate_matched_control_speaker_resumption(
    model: AudioCodecTransformer,
    test_tokens: np.ndarray,
    test_chapters: List[Tuple[int, int]],
    seq_lengths: Sequence[int],
    n_trials: int = 48,
    seg_len: int = 256,
    device: str = "cpu",
    use_bf16: bool = False,
) -> Dict[str, Any]:
    """100%-zero-probe matched-control interleaved speaker-chapter resumption (`T = 1k, 4k, 8k`).

    Treatment: `[Chapter_A[0:seg], Chapter_B[0:T-2*seg], Chapter_A[seg:2*seg]]`
    Control:   `[Chapter_C[0:seg], Chapter_B[0:T-2*seg], Chapter_A[seg:2*seg]]`
    Exact same length `T` and identical `B -> A[seg:2*seg]` speaker switch; differs ONLY in
    whether `Chapter_A[0:seg]` appeared `T - 2*seg` tokens earlier.
    `resumption_gain_nats = nll_control - nll_treatment > 0` proves true long-range retention.
    """
    model.eval()
    # Chapters long enough to serve as Chapter A or C (>= 2*seg)
    ac_chaps = [(s, e) for (s, e) in test_chapters if (e - s) >= (2 * seg_len + 2)]
    results: Dict[str, Any] = {}

    for T in seq_lengths:
        mid_len = T - 2 * seg_len
        if mid_len <= 0:
            continue
        b_chaps = [(s, e) for (s, e) in test_chapters if (e - s) >= (mid_len + 2)]
        if len(ac_chaps) < 3 or len(b_chaps) < 2:
            # Tiny smoke fallback
            if len(test_tokens) < T + 4:
                continue
            b_chaps = [(0, len(test_tokens) - 1)]
            ac_chaps = [(0, len(test_tokens) - 1)]

        rng = np.random.default_rng(202612 + T)
        tr_nlls, ct_nlls, tr_top1, ct_top1 = [], [], [], []
        n_ac, n_b = len(ac_chaps), len(b_chaps)

        for ti in range(n_trials):
            ia = ti % n_ac
            sa, ea = ac_chaps[ia]
            # Pick distinct chapters B and C whenever available
            ib_cands = [j for j in range(n_b) if b_chaps[j] != (sa, ea)] or [0]
            chosen_b = b_chaps[ib_cands[int(rng.integers(0, len(ib_cands)))]]
            sb, _ = chosen_b
            ic_cands = [j for j in range(n_ac) if ac_chaps[j] != (sa, ea) and ac_chaps[j] != chosen_b] or [ia]
            sc, _ = ac_chaps[ic_cands[int(rng.integers(0, len(ic_cands)))]]

            a_early = test_tokens[sa : sa + seg_len].astype(np.int64)
            a_resume = test_tokens[sa + seg_len : sa + 2 * seg_len].astype(np.int64)
            b_mid = test_tokens[sb : sb + mid_len].astype(np.int64)
            c_early = test_tokens[sc : sc + seg_len].astype(np.int64)

            seq_tr = np.concatenate([a_early, b_mid, a_resume])  # len T
            seq_ct = np.concatenate([c_early, b_mid, a_resume])  # len T
            pair_x = np.stack([seq_tr[:-1], seq_ct[:-1]], axis=0)  # (2, T-1)
            pair_y = np.stack([seq_tr[1:], seq_ct[1:]], axis=0)    # (2, T-1)

            xt = torch.from_numpy(pair_x).to(device)
            yt = torch.from_numpy(pair_y).to(device)
            with _amp_ctx(device, use_bf16):
                h = model.tok_emb(xt)
                for blk in model.blocks:
                    h, _ = blk(h, return_diagnostics=False)
                h = model.final_norm(h)
                # Score ONLY on the resumed Speaker A segment `a_resume[1:]` (positions T-seg .. T-2)
                s_eval = T - seg_len
                h_ev = h[:, s_eval:, :]
                y_ev = yt[:, s_eval:]
                lg = model.lm_head(h_ev).float()
            nll_tr = float(F.cross_entropy(lg[0], y_ev[0]).item())
            nll_ct = float(F.cross_entropy(lg[1], y_ev[1]).item())
            acc_tr = float((lg[0].argmax(dim=-1) == y_ev[0]).float().mean().item())
            acc_ct = float((lg[1].argmax(dim=-1) == y_ev[1]).float().mean().item())
            tr_nlls.append(nll_tr)
            ct_nlls.append(nll_ct)
            tr_top1.append(acc_tr)
            ct_top1.append(acc_ct)

        m_tr, m_ct = float(np.mean(tr_nlls)), float(np.mean(ct_nlls))
        gains = np.array(ct_nlls) - np.array(tr_nlls)
        results[f"T{T}"] = {
            "n_trials": n_trials,
            "nll_treatment": round(m_tr, 5),
            "nll_control": round(m_ct, 5),
            "resumption_gain_nats": round(m_ct - m_tr, 5),
            "resumption_gain_se": round(float(gains.std(ddof=1) / math.sqrt(max(1, len(gains)))), 5) if len(gains) > 1 else 0.0,
            "win_rate": round(float((gains > 0).mean()), 3),
            "top1_treatment": round(float(np.mean(tr_top1)), 4),
            "top1_control": round(float(np.mean(ct_top1)), 4),
        }
    return results


@torch.no_grad()
def evaluate_word_boundary_clock_lift(
    model: AudioCodecTransformer,
    test_tokens: np.ndarray,
    test_word_bounds: np.ndarray,
    seq_len: int,
    device: str,
    use_bf16: bool,
    n_windows: int = 16,
) -> Dict[str, Any]:
    """Secondary diagnostic: unsupervised alignment between learned semantic ticks `g_t` and human word onsets."""
    model.eval()
    n_win = min(n_windows, (len(test_tokens) - 1) // seq_len)
    if n_win < 1 or len(test_word_bounds) < n_win * seq_len:
        return {"layers": []}

    xs = np.stack([test_tokens[i * seq_len : (i + 1) * seq_len] for i in range(n_win)]).astype(np.int64)
    wb = np.stack([test_word_bounds[i * seq_len : (i + 1) * seq_len] for i in range(n_win)]).astype(np.bool_)
    # Skip position 0 cold-start
    wb[:, 0] = False
    mid = ~wb
    mid[:, 0] = False

    xt = torch.from_numpy(xs).to(device)
    with _amp_ctx(device, use_bf16):
        _, _, diags = model(xt, return_diagnostics=True)

    layers_out: List[Dict[str, Any]] = []
    if diags:
        for li, d in enumerate(diags):
            if d is None or "g" not in d:
                continue
            g = d["g"].float().cpu().numpy()  # (B, H_kv, T)
            entry: Dict[str, Any] = {
                "layer": li,
                "group_mean_g": [round(float(g[:, hk, 1:].mean()), 4) for hk in range(g.shape[1])],
                "group_std_g": [round(float(g[:, hk, 1:].std()), 4) for hk in range(g.shape[1])],
                "group_word_onset_lift": [],
            }
            for hk in range(g.shape[1]):
                gh = g[:, hk, :]
                on_m = float(gh[wb].mean()) if wb.any() else 0.0
                mi_m = float(gh[mid].mean()) if mid.any() else 1e-6
                entry["group_word_onset_lift"].append(round(on_m / max(mi_m, 1e-6), 3))
            if "g_forget" in d:
                gf = d["g_forget"].float().cpu().numpy()
                entry["group_forget_mean_g"] = [round(float(gf[:, hk, 1:].mean()), 4) for hk in range(gf.shape[1])]
                entry["group_forget_std_g"] = [round(float(gf[:, hk, 1:].std()), 4) for hk in range(gf.shape[1])]
                entry["group_forget_word_onset_lift"] = [
                    round(
                        (float(gf[:, hk, :][wb].mean()) if wb.any() else 0.0)
                        / max((float(gf[:, hk, :][mid].mean()) if mid.any() else 1e-6), 1e-6),
                        3,
                    )
                    for hk in range(gf.shape[1])
                ]
            if "deadzones" in d:
                entry["deadzones"] = [round(float(v), 4) for v in d["deadzones"].float().tolist()]
            if "eps" in d:
                entry["eps"] = [round(float(v), 4) for v in d["eps"].float().tolist()]
            if "lambdas" in d:
                entry["lambdas"] = [round(float(v), 5) for v in d["lambdas"].float().tolist()]
            layers_out.append(entry)
    return {"layers": layers_out}


# ---------------------------------------------------------------------------
# 2. Gate G-B3b: 100%-Frozen-Clock Multi-Key Acoustic Overwrite & Early Recall
# ---------------------------------------------------------------------------


def build_acoustic_state_batch(
    filler_tokens: np.ndarray,
    key_tokens: Sequence[int],
    val_tokens: Sequence[int],
    batch_size: int,
    seq_len: int,
    n_keys: int,
    n_updates: int,
    query_mode: str,
    rng: np.random.Generator,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Embed multi-key `[<EOT>, key, <CUE>, val]` acoustic state events inside real MLS Mimi speech."""
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    targets = np.empty((batch_size,), dtype=np.int64)
    stales = np.empty((batch_size,), dtype=np.int64)
    max_f = max(1, len(filler_tokens) - seq_len - 4)

    for b in range(batch_size):
        f_start = int(rng.integers(0, max_f))
        row = np.asarray(filler_tokens[f_start : f_start + seq_len], dtype=np.int64).copy()
        chosen_keys = rng.choice(key_tokens, size=n_keys, replace=False)
        init_vals = rng.choice(val_tokens, size=n_keys, replace=True)
        latest_vals = init_vals.copy()

        # Early initial bindings in first ~12% of audio stream
        early_cap = seq_len // 2 if seq_len < 256 else seq_len // 8
        early_span = max(4 * n_keys, min(early_cap, 256))
        early_step = max(4, early_span // n_keys)
        for i in range(n_keys):
            pos = min(seq_len - 12, i * early_step)
            row[pos] = EOT_TOKEN
            row[pos + 1] = chosen_keys[i]
            row[pos + 2] = CUE_TOKEN
            row[pos + 3] = init_vals[i]

        n_over = max(1, n_keys // 2)
        over_idx = list(range(n_over))
        untouched_idx = list(range(n_over, n_keys))

        mid_start = min(seq_len - 8, n_keys * early_step + 2)
        mid_end = max(mid_start, seq_len - 3)
        avail = max(0, (mid_end - mid_start) // 4)
        eff_u = min(n_updates, avail)
        if eff_u > 0:
            slots = mid_start + 4 * np.round(np.linspace(0, avail - 1, num=eff_u)).astype(np.int64)
            for ui, pos in enumerate(slots):
                ki = over_idx[ui % len(over_idx)]
                cands = [v for v in val_tokens if v != latest_vals[ki] and v != init_vals[ki]]
                if not cands:
                    cands = [v for v in val_tokens if v != latest_vals[ki]]
                nv = int(rng.choice(cands))
                latest_vals[ki] = nv
                row[pos] = EOT_TOKEN
                row[pos + 1] = chosen_keys[ki]
                row[pos + 2] = CUE_TOKEN
                row[pos + 3] = nv

        q_idx = int(rng.choice(over_idx if query_mode == "overwritten" else untouched_idx))
        row[-3] = EOT_TOKEN
        row[-2] = chosen_keys[q_idx]
        row[-1] = CUE_TOKEN
        targets[b] = latest_vals[q_idx]
        stales[b] = init_vals[q_idx]
        xs[b] = row

    return (
        torch.from_numpy(xs).to(device),
        torch.from_numpy(targets).to(device),
        torch.from_numpy(stales).to(device),
    )


def run_frozen_clock_early_recall_probe(
    raw_model: AudioCodecTransformer,
    train_tokens: np.ndarray,
    test_tokens: np.ndarray,
    probe_seq_len: int,
    eval_seq_lengths: Sequence[int],
    probe_steps: int,
    probe_batch_size: int,
    n_eval: int,
    device: str,
    use_bf16: bool,
) -> Dict[str, Any]:
    """Gate G-B3b: Clone checkpoint, freeze 100% of clock/conv/gate params (bitwise 0.0 drift),
    adapt readout format strictly at `probe_seq_len <= T_train`, evaluate zero-shot at 1k..8k."""
    probe_model = copy.deepcopy(raw_model).to(device)
    freeze_info = freeze_audio_clock_parameters(probe_model)
    try:
        clock_snaps = {
            n: p.detach().clone()
            for n, p in probe_model.named_parameters()
            if any(k in n for k in AUDIO_CLOCK_PARAM_NAMES)
        }
        u_snaps = [
            blk.attn.qkvu.weight.detach()[blk.attn.qkv_dim :, :].clone()
            for blk in probe_model.blocks
            if isinstance(blk.attn, HelicalAudioGQA)
        ]

        # Deterministic in-vocab Mimi semantic token pools (strictly < 2048)
        top_v = min(MIMI_VOCAB, probe_model.cfg.vocab_size - 4)
        key_tokens = [int(top_v - 40 + 2 * i) for i in range(8)]
        val_tokens = [int(top_v - 20 + i) for i in range(12)]
        val_pool_t = torch.tensor(val_tokens, device=device, dtype=torch.long)

        opt = torch.optim.AdamW(
            [p for p in probe_model.parameters() if p.requires_grad],
            lr=1.5e-4,
            betas=(0.9, 0.95),
            weight_decay=0.05,
            fused=device.startswith("cuda"),
        )
        rng = np.random.default_rng(31415)
        max_tr = max(1, len(train_tokens) - probe_seq_len - 2)
        probe_model.train()
        short_cut = int(0.35 * probe_steps)

        for step in range(1, probe_steps + 1):
            opt.zero_grad(set_to_none=True)
            starts = rng.integers(0, max_tr, size=max(1, probe_batch_size // 2))
            x_lm = torch.from_numpy(np.stack([train_tokens[s : s + probe_seq_len] for s in starts]).astype(np.int64)).to(device)
            y_lm = torch.from_numpy(np.stack([train_tokens[s + 1 : s + probe_seq_len + 1] for s in starts]).astype(np.int64)).to(device)

            cur_T = min(256, probe_seq_len) if (step <= short_cut and probe_seq_len >= 256) else probe_seq_len
            q_mode = "overwritten" if (step % 2 == 1) else "untouched"
            x_kv, y_kv, _ = build_acoustic_state_batch(
                filler_tokens=train_tokens,
                key_tokens=key_tokens,
                val_tokens=val_tokens,
                batch_size=max(1, probe_batch_size // 2),
                seq_len=cur_T,
                n_keys=8,
                n_updates=6 if cur_T <= 256 else 10,
                query_mode=q_mode,
                rng=rng,
                device=device,
            )
            with _amp_ctx(device, use_bf16):
                _, loss_lm, _ = probe_model(x_lm, targets=y_lm)
                lg_kv, _, _ = probe_model(x_kv)
                loss_kv = F.cross_entropy(lg_kv[:, 0, :], y_kv)
                assert loss_lm is not None
                loss = 0.5 * loss_lm + 0.5 * loss_kv
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in probe_model.parameters() if p.requires_grad], 1.0)
            opt.step()

        # Verify bitwise 0.0 clock drift!
        max_drift = 0.0
        for n, snap in clock_snaps.items():
            cur = dict(probe_model.named_parameters())[n].detach()
            max_drift = max(max_drift, float((cur - snap).abs().max().item()))
        u_i = 0
        for blk in probe_model.blocks:
            if isinstance(blk.attn, HelicalAudioGQA):
                cur_u = blk.attn.qkvu.weight.detach()[blk.attn.qkv_dim :, :]
                max_drift = max(max_drift, float((cur_u - u_snaps[u_i]).abs().max().item()))
                u_i += 1
        assert max_drift == 0.0, f"Frozen clock drifted during probe: {max_drift}"

        probe_model.eval()
        horizons: Dict[str, Any] = {}
        with torch.no_grad():
            for T in eval_seq_lengths:
                if len(test_tokens) <= T + 8:
                    continue
                eff_bs = 1 if T >= 8192 else (2 if T >= 4096 else max(1, min(8, probe_batch_size)))
                n_b = max(1, n_eval // eff_bs)
                erng = np.random.default_rng(9000 + T)
                h_res: Dict[str, float] = {}
                for q_mode in ("overwritten", "untouched"):
                    hits, stale_hits, tot = 0, 0, 0
                    for _ in range(n_b):
                        x, y, y_st = build_acoustic_state_batch(
                            filler_tokens=test_tokens,
                            key_tokens=key_tokens,
                            val_tokens=val_tokens,
                            batch_size=eff_bs,
                            seq_len=T,
                            n_keys=8,
                            n_updates=max(8, T // 256),
                            query_mode=q_mode,
                            rng=erng,
                            device=device,
                        )
                        with _amp_ctx(device, use_bf16):
                            lg, _, _ = probe_model(x)
                        pool_lg = lg[:, 0, :].index_select(-1, val_pool_t)
                        preds = val_pool_t[pool_lg.argmax(dim=-1)]
                        hits += int((preds == y).sum().item())
                        if q_mode == "overwritten":
                            stale_hits += int(((preds != y) & (preds == y_st)).sum().item())
                        tot += int(y.numel())
                    h_res[f"{q_mode}_acc"] = round(hits / max(1, tot), 4)
                    if q_mode == "overwritten":
                        h_res["overwritten_stale_err"] = round(stale_hits / max(1, tot), 4)
                horizons[f"T{T}"] = h_res

        return {
            "frozen_clock_params": freeze_info["frozen_clock_params"],
            "verified_max_clock_drift": max_drift,
            "horizons": horizons,
        }
    finally:
        for h in freeze_info["hook_handles"]:
            h.remove()
        if freeze_info["opt_handle"] is not None:
            freeze_info["opt_handle"].remove()


@torch.no_grad()
def benchmark_inference_tps(
    model: AudioCodecTransformer, seq_len: int, batch_size: int, device: str, use_bf16: bool
) -> float:
    model.eval()
    x = torch.randint(0, MIMI_VOCAB, (batch_size, seq_len), device=device)
    for _ in range(2):
        with _amp_ctx(device, use_bf16):
            model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 5
    for _ in range(iters):
        with _amp_ctx(device, use_bf16):
            model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return round((iters * batch_size * seq_len) / max(1e-6, time.perf_counter() - t0), 1)


# ---------------------------------------------------------------------------
# 3. Single-Arm Training & Full Evaluation Driver
# ---------------------------------------------------------------------------


def train_and_evaluate_audio_arm(
    arm: str,
    cfg: AudioCodecLMConfig,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    test_tokens: np.ndarray,
    test_chapters: List[Tuple[int, int]],
    test_word_bounds: np.ndarray,
    vb_bundle: Dict[str, np.ndarray],
    steps: int,
    seq_len: int,
    micro_batch_size: int,
    grad_accum: int,
    eval_extrap_lengths: Sequence[int],
    probe_steps: int,
    probe_eval_lengths: Sequence[int],
    n_eval_probe: int,
    seed: int = 0,
    device: str = "cpu",
    max_arm_seconds: Optional[float] = 1850.0,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()

    raw_model = AudioCodecTransformer(cfg, arm=arm).to(device)
    n_params = raw_model.count_parameters()
    model_train: Any = (
        torch.compile(raw_model) if (device.startswith("cuda") and hasattr(torch, "compile")) else raw_model
    )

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
        lr=6e-4,
        betas=(0.9, 0.95),
        fused=device.startswith("cuda"),
    )

    lr_max, lr_min = 6e-4, 6e-5
    warmup = max(5, min(100, steps // 10))
    global_batch = micro_batch_size * grad_accum
    max_start = max(1, len(train_tokens) - seq_len - 1)
    loss_log: List[float] = []
    t_start = time.time()
    completed_steps = 0
    step_tps_samples: List[float] = []

    for step in range(steps):
        if max_arm_seconds is not None and (time.time() - t_start) > max_arm_seconds:
            print(f"[BUDGET STOP] {arm} hit {max_arm_seconds:.0f}s at step {step}/{steps}", flush=True)
            break

        if step < warmup:
            lr = lr_max * float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        t_step = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for ai in range(grad_accum):
            # Strictly sequential non-overlapping token cursor (identical across all 5 arms!)
            base_idx = step * global_batch + ai * micro_batch_size
            xs = np.empty((micro_batch_size, seq_len), dtype=np.int64)
            ys = np.empty((micro_batch_size, seq_len), dtype=np.int64)
            for bi in range(micro_batch_size):
                st = ((base_idx + bi) * seq_len) % max_start
                chunk = train_tokens[st : st + seq_len + 1]
                xs[bi] = chunk[:-1]
                ys[bi] = chunk[1:]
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
        if step >= max(3, warmup // 4):
            dt_s = max(1e-6, time.perf_counter() - t_step)
            step_tps_samples.append((global_batch * seq_len) / dt_s)

        if completed_steps % max(1, steps // 10) == 0 or completed_steps == steps:
            loss_log.append(round(step_loss, 4))
            print(f"[{arm}] step {completed_steps}/{steps} loss={step_loss:.4f} ({time.time()-t_start:.1f}s)", flush=True)

    pretrain_sec = round(time.time() - t_start, 2)
    train_tps = round(float(np.median(step_tps_samples)), 1) if step_tps_samples else 0.0

    # Save pure unprobed bf16 checkpoint BEFORE any probes
    saved_ckpt: Optional[str] = None
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arm": arm,
                "seed": seed,
                "params": n_params,
                "layer_dffs": raw_model.layer_dffs,
                "completed_steps": completed_steps,
                "tokens_trained": completed_steps * global_batch * seq_len,
                "cfg": asdict(cfg),
                "state_dict": {
                    k: v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()
                    for k, v in raw_model.state_dict().items()
                },
            },
            checkpoint_path,
        )
        saved_ckpt = str(checkpoint_path)

    # Evaluations (all on pure unprobed checkpoint first)
    val_id = evaluate_id_test_nll(raw_model, val_tokens, seq_len, max(1, micro_batch_size // 2), device, use_bf16)
    test_id = evaluate_id_test_nll(raw_model, test_tokens, seq_len, max(1, micro_batch_size // 2), device, use_bf16)
    print(f"[{arm}] G-B1 MLS test NLL={test_id['nll_nats']:.5f} (PPL={test_id['ppl']:.2f})", flush=True)

    vb_eval = evaluate_voicebank_ood_invariance(raw_model, vb_bundle, seq_len, device, use_bf16)
    print(f"[{arm}] G-B2 VoiceBank deltas={vb_eval['deltas_vs_clean_1.0x']}", flush=True)

    extrap = evaluate_single_chapter_extrapolation(raw_model, test_tokens, test_chapters, eval_extrap_lengths, device, use_bf16)
    print(f"[{arm}] G-B3a Extrap={ {k: v['overall_nll'] for k, v in extrap.items()} }", flush=True)

    echo = evaluate_zero_probe_delayed_echo(
        raw_model, test_tokens, probe_eval_lengths, n_trials=48 if device.startswith("cuda") else 4, device=device, use_bf16=use_bf16
    )
    word_lift = evaluate_word_boundary_clock_lift(raw_model, test_tokens, test_word_bounds, seq_len, device, use_bf16)

    long_T_bench = max(eval_extrap_lengths)
    inf_tps_long = benchmark_inference_tps(raw_model, long_T_bench, batch_size=1, device=device, use_bf16=use_bf16)

    # Gate G-B3b: 100%-frozen-clock early-utterance recall probe on cloned model (skipped if probe_steps <= 0)
    if probe_steps > 0:
        frozen_probe = run_frozen_clock_early_recall_probe(
            raw_model=raw_model,
            train_tokens=train_tokens,
            test_tokens=test_tokens,
            probe_seq_len=seq_len,
            eval_seq_lengths=probe_eval_lengths,
            probe_steps=probe_steps,
            probe_batch_size=min(16, max(2, micro_batch_size)),
            n_eval=n_eval_probe,
            device=device,
            use_bf16=use_bf16,
        )
        print(f"[{arm}] G-B3b Frozen-Clock Recall={frozen_probe['horizons']}", flush=True)
    else:
        frozen_probe = {"skipped": True, "horizons": {}}

    sp_resumption = evaluate_matched_control_speaker_resumption(
        raw_model,
        test_tokens=test_tokens,
        test_chapters=test_chapters,
        seq_lengths=probe_eval_lengths,
        n_trials=48 if device.startswith("cuda") else 4,
        seg_len=256 if seq_len >= 1024 else max(16, seq_len // 4),
        device=device,
        use_bf16=use_bf16,
    )
    print(f"[{arm}] Zero-Probe Speaker Resumption={ {k: v['resumption_gain_nats'] for k, v in sp_resumption.items()} }", flush=True)

    extrap_vm: Optional[Dict[str, Any]] = None
    sp_resumption_vm: Optional[Dict[str, Any]] = None
    if arm == "split_ema2_nope_vault_audio":
        raw_model.set_vault_mscale(True, orig_max_len=seq_len, beta=0.1)
        extrap_vm = evaluate_single_chapter_extrapolation(raw_model, test_tokens, test_chapters, eval_extrap_lengths, device, use_bf16)
        sp_resumption_vm = evaluate_matched_control_speaker_resumption(
            raw_model,
            test_tokens=test_tokens,
            test_chapters=test_chapters,
            seq_lengths=probe_eval_lengths,
            n_trials=48 if device.startswith("cuda") else 4,
            seg_len=256 if seq_len >= 1024 else max(16, seq_len // 4),
            device=device,
            use_bf16=use_bf16,
        )
        raw_model.set_vault_mscale(False, orig_max_len=seq_len, beta=0.1)
        print(f"[{arm}+vault_mscale] G-B3a Extrap={ {k: v['overall_nll'] for k, v in extrap_vm.items()} }", flush=True)
        print(f"[{arm}+vault_mscale] Speaker Resumption={ {k: v['resumption_gain_nats'] for k, v in sp_resumption_vm.items()} }", flush=True)

    total_wall = round(time.time() - t_start, 2)
    est_usd = round(total_wall * H100_RATE_PER_SEC, 3) if device.startswith("cuda") else 0.0
    return {
        "arm": arm,
        "seed": seed,
        "params": n_params,
        "d_ff_mean": raw_model.d_ff,
        "layer_dffs": raw_model.layer_dffs,
        "completed_steps": completed_steps,
        "tokens_trained": completed_steps * global_batch * seq_len,
        "pretrain_sec": pretrain_sec,
        "total_wall_sec": total_wall,
        "estimated_h100_usd": est_usd,
        "train_tok_per_sec": train_tps,
        f"infer_tok_per_sec_T{long_T_bench}": inf_tps_long,
        "loss_curve": loss_log,
        "val_id": val_id,
        "test_id": test_id,
        "voicebank_ood": vb_eval,
        "single_chapter_extrap": extrap,
        "single_chapter_extrap_vault_mscale": extrap_vm,
        "zero_probe_echo": echo,
        "speaker_resumption": sp_resumption,
        "speaker_resumption_vault_mscale": sp_resumption_vm,
        "frozen_clock_recall": frozen_probe,
        "word_boundary_clock_lift": word_lift,
        "checkpoint_path": saved_ckpt,
    }


# ---------------------------------------------------------------------------
# 4. Literal PREREG Verdict Scorer & Markdown Report Formatter
# ---------------------------------------------------------------------------


def score_prereg_gates(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_arm = {r["arm"]: r for r in runs}
    req = ("standard_rope", "cd_rope_causal", "fox_dekker_scalar", "helical_gqa_v21", "helical_gqa_v21_deadzone")
    if not all(a in by_arm for a in req):
        return {"complete": False, "note": "Not all 5 arms present"}

    std = by_arm["standard_rope"]
    cd = by_arm["cd_rope_causal"]
    fox = by_arm["fox_dekker_scalar"]
    h0 = by_arm["helical_gqa_v21"]
    hdz = by_arm["helical_gqa_v21_deadzone"]

    # G-B1: ID MLS test NLL
    best_hel_id = min(h0["test_id"]["nll_nats"], hdz["test_id"]["nll_nats"])
    gb1_vs_std = std["test_id"]["nll_nats"] - best_hel_id
    gb1_pass = (
        gb1_vs_std >= 0.020
        and best_hel_id < cd["test_id"]["nll_nats"]
        and best_hel_id < fox["test_id"]["nll_nats"]
    )

    # G-B2a: VoiceBank 3-condition mean speech-transition NLL degradation vs standard & cd_rope
    d_std = std["voicebank_ood"]["deltas_vs_clean_1.0x"]["mean_3cond_delta_transition"]
    d_cd = cd["voicebank_ood"]["deltas_vs_clean_1.0x"]["mean_3cond_delta_transition"]
    d_hdz = hdz["voicebank_ood"]["deltas_vs_clean_1.0x"]["mean_3cond_delta_transition"]
    red_vs_std = (d_std - d_hdz) / max(abs(d_std), 1e-6) if d_std > 0 else float("nan")
    red_vs_cd = (d_cd - d_hdz) / max(abs(d_cd), 1e-6) if d_cd > 0 else float("nan")
    abs_beats_both = all(
        hdz["voicebank_ood"][c]["nll_speech_transition"] < min(std["voicebank_ood"][c]["nll_speech_transition"], cd["voicebank_ood"][c]["nll_speech_transition"])
        for c in ("clean_0.5x", "clean_1.5x", "noisy_pause2s")
    )
    if d_std > 0.01 and d_cd > 0.01:
        gb2a_pass = (red_vs_std >= 0.30) and (red_vs_cd >= 0.30)
    else:
        gb2a_pass = abs_beats_both and (d_hdz <= min(d_std, d_cd))

    # G-B2b: 0.5x vs 1.0x vault clock advance ratio < 1.35x
    clk_ratio_05 = hdz["voicebank_ood"]["deltas_vs_clean_1.0x"]["clean_0.5x"]["vault_clock_ratio_vs_1x"]
    gb2b_pass = clk_ratio_05 < 1.35

    # G-B3a: Unprobed 16k single-chapter extrapolation
    max_t_key = max(h0["single_chapter_extrap"].keys(), key=lambda k: int(k[1:]))
    best_hel_ext = min((h0, hdz), key=lambda r: r["single_chapter_extrap"][max_t_key]["overall_nll"])
    h_ext = best_hel_ext["single_chapter_extrap"][max_t_key]
    std_ext = std["single_chapter_extrap"][max_t_key]
    cd_ext = cd["single_chapter_extrap"][max_t_key]
    gb3a_pass = (
        h_ext["q4_minus_q1"] <= 0.15
        and (std_ext["overall_nll"] - h_ext["overall_nll"]) >= 0.50
        and (cd_ext["overall_nll"] - h_ext["overall_nll"]) >= 0.50
    )

    # G-B3b: Frozen-clock untouched early-utterance recall at longest probed horizon (T=8192 in pilot)
    max_p_key = max(h0["frozen_clock_recall"]["horizons"].keys(), key=lambda k: int(k[1:]))
    best_hel_unt = max(
        h0["frozen_clock_recall"]["horizons"][max_p_key]["untouched_acc"],
        hdz["frozen_clock_recall"]["horizons"][max_p_key]["untouched_acc"],
    )
    fox_unt = fox["frozen_clock_recall"]["horizons"][max_p_key]["untouched_acc"]
    gb3b_gap_pp = round((best_hel_unt - fox_unt) * 100.0, 2)
    gb3b_pass = (best_hel_unt - fox_unt) >= 0.40

    return {
        "complete": True,
        "G_B1_id_nll": {
            "pass": gb1_pass,
            "best_helical_nll": best_hel_id,
            "gain_vs_standard_nats": round(gb1_vs_std, 5),
            "gain_vs_cd_rope_nats": round(cd["test_id"]["nll_nats"] - best_hel_id, 5),
            "gain_vs_fox_nats": round(fox["test_id"]["nll_nats"] - best_hel_id, 5),
        },
        "G_B2a_ood_invariance": {
            "pass": gb2a_pass,
            "mean_3cond_delta_std": d_std,
            "mean_3cond_delta_cd": d_cd,
            "mean_3cond_delta_helical_dz": d_hdz,
            "reduction_vs_std": round(red_vs_std, 3) if not math.isnan(red_vs_std) else None,
            "reduction_vs_cd": round(red_vs_cd, 3) if not math.isnan(red_vs_cd) else None,
            "abs_beats_both_all3": abs_beats_both,
        },
        "G_B2b_rate_clock": {
            "pass": gb2b_pass,
            "helical_dz_vault_clock_ratio_05x": clk_ratio_05,
            "raw_frame_ratio_05x": hdz["voicebank_ood"]["deltas_vs_clean_1.0x"]["clean_0.5x"]["frame_ratio_vs_1x"],
        },
        "G_B3a_extrapolation": {
            "pass": gb3a_pass,
            "horizon": max_t_key,
            "best_helical_arm": best_hel_ext["arm"],
            "best_helical_nll": h_ext["overall_nll"],
            "best_helical_q4_minus_q1": h_ext["q4_minus_q1"],
            "gain_vs_std_nats": round(std_ext["overall_nll"] - h_ext["overall_nll"], 4),
            "gain_vs_cd_nats": round(cd_ext["overall_nll"] - h_ext["overall_nll"], 4),
        },
        "G_B3b_early_recall": {
            "pass": gb3b_pass,
            "horizon": max_p_key,
            "best_helical_untouched_acc": best_hel_unt,
            "fox_untouched_acc": fox_unt,
            "gap_vs_fox_pp": gb3b_gap_pp,
        },
        "overall_pass": bool(gb1_pass and gb2a_pass and gb2b_pass and gb3a_pass and gb3b_pass),
    }


def format_markdown_summary(payload: Dict[str, Any]) -> str:
    runs = payload["runs"]
    gates = payload["prereg_gates"]
    lines = [
        f"# Phase 1 Results — 1D Audio Codec LM (`124M`, `kyutai/mimi` RVQ-0, `mode={payload['mode']}`)\n",
        f"- **Estimated total Modal H100 spend:** **`${payload['estimated_total_usd']:.2f}`** (wall clock: `{payload['wall_clock_sec']:.1f}s` parallel across `{len(runs)}` arms)",
        f"- **Overall Pre-Registered Verdict (`PREREG_AUDIO_CODEC_124M.md`):** **`{'PASS' if gates.get('overall_pass') else 'FAIL / PARTIAL'}`**\n",
        "## 1. Gate G-B1 — In-Distribution MLS Test NLL (`T = 1024`) & Throughput\n",
        "| Arm | Params | MLS Val NLL | MLS Test NLL ↓ | MLS Test PPL ↓ | Train tok/s | Long Inf tok/s | Cost USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    long_k = [k for k in runs[0].keys() if k.startswith("infer_tok_per_sec_")][0]
    for r in runs:
        lines.append(
            f"| `{r['arm']}` | `{r['params']:,d}` | `{r['val_id']['nll_nats']:.5f}` | "
            f"**`{r['test_id']['nll_nats']:.5f}`** | `{r['test_id']['ppl']:.2f}` | "
            f"`{r['train_tok_per_sec']:,.0f}` | `{r[long_k]:,.0f}` | `${r['estimated_h100_usd']:.2f}` |"
        )

    lines += [
        "\n## 2. Gate G-B2 — Zero-Shot VoiceBank-DEMAND Speaking-Rate & Noisy-Pause Invariance\n",
        "| Arm | `clean 1.0×` Tr-NLL | `0.5×` Tr-NLL (`Δ`) | `1.5×` Tr-NLL (`Δ`) | `noisy+2s` Tr-NLL (`Δ`) | Mean 3-Cond `Δ` ↓ | `0.5×` Vault Clock Ratio (`1.84×` frames) | `noisy+2s` Vault Clock Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        vb = r["voicebank_ood"]
        dl = vb["deltas_vs_clean_1.0x"]
        lines.append(
            f"| `{r['arm']}` | `{vb['clean_1.0x']['nll_speech_transition']:.4f}` | "
            f"`{vb['clean_0.5x']['nll_speech_transition']:.4f}` (`{dl['clean_0.5x']['delta_nll_speech_transition']:+.4f}`) | "
            f"`{vb['clean_1.5x']['nll_speech_transition']:.4f}` (`{dl['clean_1.5x']['delta_nll_speech_transition']:+.4f}`) | "
            f"`{vb['noisy_pause2s']['nll_speech_transition']:.4f}` (`{dl['noisy_pause2s']['delta_nll_speech_transition']:+.4f}`) | "
            f"**`{dl['mean_3cond_delta_transition']:+.4f}`** | "
            f"**`{dl['clean_0.5x']['vault_clock_ratio_vs_1x']:.3f}×`** | "
            f"`{dl['noisy_pause2s']['vault_clock_ratio_vs_1x']:.3f}×` |"
        )

    ext_keys = list(runs[0]["single_chapter_extrap"].keys())
    lines += [
        "\n## 3. Gate G-B3a — Unprobed Single-Chapter Audiobook Extrapolation (`MLS test`)\n",
        "| Arm | " + " | ".join(f"{k} NLL (`Q4-Q1`)" for k in ext_keys) + " |",
        "|---|" + "|".join(["---:"] * len(ext_keys)) + "|",
    ]
    for r in runs:
        cells = [
            f"`{r['single_chapter_extrap'][k]['overall_nll']:.4f}` (`{r['single_chapter_extrap'][k]['q4_minus_q1']:+.3f}`)"
            for k in ext_keys
        ]
        lines.append(f"| `{r['arm']}` | " + " | ".join(cells) + " |")

    p_keys = list(runs[0]["frozen_clock_recall"]["horizons"].keys()) if runs[0].get("frozen_clock_recall", {}).get("horizons") else []
    if p_keys:
        lines += [
            "\n## 4. Gate G-B3b — 100%-Frozen-Clock Acoustic Recall (`overwritten` / `untouched`) & Zero-Probe Echo\n",
            "| Arm | " + " | ".join(f"{k} Over / Untouched" for k in p_keys) + " | " + " | ".join(f"Echo {k} `ΔNLL` / Top1" for k in p_keys) + " |",
            "|---|" + "|".join(["---:"] * (2 * len(p_keys))) + "|",
        ]
        for r in runs:
            h_map = r.get("frozen_clock_recall", {}).get("horizons", {})
            p_cells = [
                f"`{h_map[k]['overwritten_acc']:.3f}` / **`{h_map[k]['untouched_acc']:.3f}`**" if k in h_map else "—"
                for k in p_keys
            ]
            e_cells = [
                f"`{r['zero_probe_echo'][k]['echo_nll_gain']:+.3f}` / `{r['zero_probe_echo'][k]['echo_top1_acc']:.3f}`"
                if k in r.get("zero_probe_echo", {}) else "—"
                for k in p_keys
            ]
            lines.append(f"| `{r['arm']}` | " + " | ".join(p_cells + e_cells) + " |")

    sp_keys = list(runs[0]["speaker_resumption"].keys()) if runs[0].get("speaker_resumption") else []
    if sp_keys:
        lines += [
            "\n## 4b. Zero-Probe Matched-Control Interleaved Speaker-Chapter Resumption (`Gain = Control - Treatment > 0`)\n",
            "| Arm | " + " | ".join(f"{k} Gain ± SE (Win%)" for k in sp_keys) + " |",
            "|---|" + "|".join(["---:"] * len(sp_keys)) + "|",
        ]
        for r in runs:
            sm = r.get("speaker_resumption", {})
            s_cells = [
                f"**`{sm[k]['resumption_gain_nats']:+.4f}`** ± `{sm[k]['resumption_gain_se']:.4f}` (`{sm[k]['win_rate']:.0%}`)"
                if k in sm else "—"
                for k in sp_keys
            ]
            lines.append(f"| `{r['arm']}` | " + " | ".join(s_cells) + " |")

    lines += ["\n## 5. Literal Kill-Gate Scorecard\n", "```json", json.dumps(gates, indent=2), "```\n"]
    return "\n".join(lines)


def score_closure_gates(runs_7: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Score immutable `PREREG_AUDIO_CLOSURE_ADDENDUM.md` Gate C-PASS literally across all 7 arms."""
    by_arm = {r["arm"]: r for r in runs_7}
    new_arms = [a for a in ("split_ema2_linear_audio", "decoupled_ema_rot_linear_forget") if a in by_arm]
    if not new_arms or "fox_dekker_scalar" not in by_arm or "standard_rope" not in by_arm:
        return {"complete": False}

    std = by_arm["standard_rope"]
    fox = by_arm["fox_dekker_scalar"]
    best_new = min((by_arm[a] for a in new_arms), key=lambda r: r["test_id"]["nll_nats"])

    def _max_nonvault_lift(r: Dict[str, Any]) -> float:
        best_l = 0.0
        for L in r.get("word_boundary_clock_lift", {}).get("layers", []):
            for key in ("group_forget_word_onset_lift", "group_word_onset_lift"):
                vals = L.get(key)
                if vals and len(vals) > 1:
                    best_l = max(best_l, float(max(vals[1:])))
        return round(best_l, 3)

    per_arm_scores: Dict[str, Any] = {}
    any_pass = False
    for a in new_arms:
        r = by_arm[a]
        id_nll = r["test_id"]["nll_nats"]
        c1_id = id_nll <= 3.744

        vb = r["voicebank_ood"]
        dl = vb["deltas_vs_clean_1.0x"]
        vb_clean_tr = vb["clean_1.0x"]["nll_speech_transition"]
        vb_noisy_onset = vb["noisy_pause2s"]["nll_pause_onset"]
        fox_noisy_onset = fox["voicebank_ood"]["noisy_pause2s"]["nll_pause_onset"]
        noisy_vclk = dl["noisy_pause2s"]["vault_clock_ratio_vs_1x"]
        c2_ood = (vb_clean_tr <= 3.790) and (vb_noisy_onset < fox_noisy_onset) and (noisy_vclk < 1.40)

        max_lift = _max_nonvault_lift(r)
        vb_05_tr = vb["clean_0.5x"]["nll_speech_transition"]
        sp_8k = r.get("speaker_resumption", {}).get("T8192", {}).get("resumption_gain_nats", float("-inf"))
        fox_sp_8k = fox.get("speaker_resumption", {}).get("T8192", {}).get("resumption_gain_nats", float("inf"))
        c3_mech = (max_lift >= 3.0) or (vb_05_tr <= 3.710) or (sp_8k > fox_sp_8k)

        passed = bool(c1_id and c2_ood and c3_mech)
        any_pass = any_pass or passed
        per_arm_scores[a] = {
            "pass": passed,
            "c1_id_nll_le_3.744": c1_id,
            "test_nll": id_nll,
            "gain_vs_std": round(std["test_id"]["nll_nats"] - id_nll, 5),
            "gain_vs_fox": round(fox["test_id"]["nll_nats"] - id_nll, 5),
            "c2_ood_clean_and_noise": c2_ood,
            "vb_clean_1x_tr": vb_clean_tr,
            "vb_noisy_onset": vb_noisy_onset,
            "fox_noisy_onset": fox_noisy_onset,
            "noisy_vault_clock_ratio": noisy_vclk,
            "c3_mech_win": c3_mech,
            "max_nonvault_word_lift": max_lift,
            "vb_05x_tr": vb_05_tr,
            "t8192_speaker_resumption_gain": sp_8k if sp_8k != float("-inf") else None,
            "fox_t8192_speaker_resumption_gain": fox_sp_8k if fox_sp_8k != float("inf") else None,
        }

    return {
        "complete": True,
        "best_closure_arm": best_new["arm"],
        "per_arm": per_arm_scores,
        "overall_pass": any_pass,
    }


# ---------------------------------------------------------------------------
# 5. Modal Cloud App (Lazy-loaded so `--local-smoke` works with zero Modal deps)
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False

LOCAL_VB_NPZ = Path(__file__).resolve().parent / "audit_data/voicebank_mimi_eval.npz"

if HAS_MODAL:
    app = modal.App("helical-mrope-audio-codec-124m")
    data_vol = modal.Volume.from_name("helical-mrope-audio-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.5.0", "triton>=3.0.0", "numpy", "pyarrow", "huggingface_hub")
        .add_local_python_source("helical_mrope")
        .add_local_file(str(LOCAL_VB_NPZ), "/assets/voicebank_mimi_eval.npz")
    )

    @app.function(image=image, cpu=8.0, memory=16384, volumes={"/cache": data_vol}, timeout=2400)
    def prepare_mls_mimi_shards(n_train_shards: int = 6) -> Dict[str, Any]:
        """Download & chapter-order `anilkeshwani/mls-mimi-srvq_0` into persistent uint16 shards once."""
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq

        out_dir = Path("/cache/mls_mimi_srvq0")
        out_dir.mkdir(parents=True, exist_ok=True)
        train_path = out_dir / f"train_{n_train_shards}shards.bin"
        val_path = out_dir / "val.bin"
        test_path = out_dir / "test.bin"
        test_wb_path = out_dir / "test_word_bounds.bin"
        meta_path = out_dir / f"meta_{n_train_shards}shards.json"

        if all(p.exists() for p in (train_path, val_path, test_path, test_wb_path, meta_path)):
            meta = json.loads(meta_path.read_text())
            meta["cached"] = True
            return meta

        repo = "anilkeshwani/mls-mimi-srvq_0"

        def _pack_parquet_chapters(
            pq_path: str, out_file, with_word_bounds: bool = False
        ) -> Tuple[int, List[Tuple[int, int]], Optional[np.ndarray]]:
            cols = ["ID", "speech_tokens"] + (["aligned_token_start_time"] if with_word_bounds else [])
            tbl = pq.read_table(pq_path, columns=cols)
            ids = tbl["ID"].to_pylist()
            toks_col = tbl["speech_tokens"].to_pylist()
            starts_col = tbl["aligned_token_start_time"].to_pylist() if with_word_bounds else None

            chapters: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)
            for row_i, uid in enumerate(ids):
                spk, book, utt = uid.split("_")
                chapters[(spk, book)].append((int(utt), row_i))

            written = 0
            chap_spans: List[Tuple[int, int]] = []
            wb_chunks: List[np.ndarray] = []

            for key in sorted(chapters.keys()):
                rows = sorted(chapters[key], key=lambda pair: pair[0])
                c_start = written
                c_toks: List[int] = []
                c_wb: List[np.ndarray] = []
                for _, ri in rows:
                    st = toks_col[ri]
                    c_toks.extend(st)
                    if with_word_bounds and starts_col is not None:
                        m = np.zeros(len(st), dtype=np.uint8)
                        for t_sec in starts_col[ri]:
                            fi = int(t_sec * 12.5)
                            if 0 <= fi < len(st):
                                m[fi] = 1
                        c_wb.append(m)
                c_toks.append(EOT_TOKEN)
                arr = np.asarray(c_toks, dtype=np.uint16)
                out_file.write(arr.tobytes())
                c_end = c_start + len(arr) - 1  # exclude trailing EOT from chapter span
                chap_spans.append((c_start, c_end))
                written += len(arr)
                if with_word_bounds:
                    wb_chunks.append(np.concatenate(c_wb + [np.zeros(1, dtype=np.uint8)]))

            wb_arr = np.concatenate(wb_chunks) if (with_word_bounds and wb_chunks) else None
            return written, chap_spans, wb_arr

        t0 = time.time()
        # 1. Validation & Test
        val_pq = hf_hub_download(repo, "validation/validation-1-of-1-mls-mimi-srvq_0.parquet", repo_type="dataset")
        with open(val_path, "wb") as fv:
            val_toks, _, _ = _pack_parquet_chapters(val_pq, fv, with_word_bounds=False)
        test_pq = hf_hub_download(repo, "test/test-1-of-1-mls-mimi-srvq_0.parquet", repo_type="dataset")
        with open(test_path, "wb") as ft:
            test_toks, test_chaps, test_wb = _pack_parquet_chapters(test_pq, ft, with_word_bounds=True)
        assert test_wb is not None
        test_wb.tofile(test_wb_path)
        print(f"[prep] val={val_toks:,}, test={test_toks:,}, test_chapters={len(test_chaps)} ({time.time()-t0:.1f}s)", flush=True)

        # 2. Train shards (train-01..0N-of-22)
        train_tot = 0
        with open(train_path, "wb") as ftr:
            for si in range(1, n_train_shards + 1):
                fname = f"train/train-{si:02d}-of-22-mls-mimi-srvq_0.parquet"
                local_pq = hf_hub_download(repo, fname, repo_type="dataset")
                n_w, _, _ = _pack_parquet_chapters(local_pq, ftr, with_word_bounds=False)
                train_tot += n_w
                print(f"[prep] shard {si}/{n_train_shards}: +{n_w:,} -> {train_tot:,} ({time.time()-t0:.1f}s)", flush=True)

        meta = {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "test_path": str(test_path),
            "test_wb_path": str(test_wb_path),
            "train_tokens": int(train_tot),
            "val_tokens": int(val_toks),
            "test_tokens": int(test_toks),
            "test_chapters": test_chaps,
            "prep_sec": round(time.time() - t0, 1),
            "cached": False,
        }
        meta_path.write_text(json.dumps(meta))
        data_vol.commit()
        return meta

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=2400)
    def run_audio_arm_h100(
        arm: str,
        mode: str,
        shard_meta: Dict[str, Any],
        steps: int,
        seq_len: int,
        micro_batch_size: int,
        grad_accum: int,
        eval_extrap_lengths: List[int],
        probe_steps: int,
        probe_eval_lengths: List[int],
        n_eval_probe: int,
        seed: int,
        max_arm_seconds: float,
    ) -> Dict[str, Any]:
        data_vol.reload()
        train_toks = np.memmap(shard_meta["train_path"], dtype=np.uint16, mode="r")
        val_toks = np.memmap(shard_meta["val_path"], dtype=np.uint16, mode="r")
        test_toks = np.memmap(shard_meta["test_path"], dtype=np.uint16, mode="r")
        test_wb = np.memmap(shard_meta["test_wb_path"], dtype=np.uint8, mode="r")
        test_chaps = [tuple(x) for x in shard_meta["test_chapters"]]
        vb_npz = np.load("/assets/voicebank_mimi_eval.npz")
        vb_bundle = {k: vb_npz[k] for k in vb_npz.files}

        cfg = AudioCodecLMConfig()
        ckpt_subdir = "pilot" if mode in ("closure", "arm8_nope_vault") else mode
        ckpt_path = Path(f"/cache/checkpoints/{ckpt_subdir}/{arm}_seed{seed}.pt")
        res = train_and_evaluate_audio_arm(
            arm=arm,
            cfg=cfg,
            train_tokens=train_toks,
            val_tokens=val_toks,
            test_tokens=test_toks,
            test_chapters=test_chaps,
            test_word_bounds=test_wb,
            vb_bundle=vb_bundle,
            steps=steps,
            seq_len=seq_len,
            micro_batch_size=micro_batch_size,
            grad_accum=grad_accum,
            eval_extrap_lengths=eval_extrap_lengths,
            probe_steps=probe_steps,
            probe_eval_lengths=probe_eval_lengths,
            n_eval_probe=n_eval_probe,
            seed=seed,
            device="cuda",
            max_arm_seconds=max_arm_seconds,
            checkpoint_path=ckpt_path,
        )
        data_vol.commit()
        return res

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=900)
    def eval_cached_speaker_resumption_h100(
        arms: List[str],
        shard_meta: Dict[str, Any],
        seq_lengths: List[int],
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Evaluate matched-control zero-probe speaker resumption on already-saved pure pilot checkpoints."""
        t0 = time.time()
        data_vol.reload()
        test_toks = np.memmap(shard_meta["test_path"], dtype=np.uint16, mode="r")
        test_chaps = [tuple(x) for x in shard_meta["test_chapters"]]
        use_bf16 = torch.cuda.is_bf16_supported()
        out: Dict[str, Any] = {}
        for arm in arms:
            ckpt_p = Path(f"/cache/checkpoints/pilot/{arm}_seed{seed}.pt")
            if not ckpt_p.exists():
                print(f"[resump-eval] Missing checkpoint {ckpt_p}, skipping", flush=True)
                continue
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            cfg = AudioCodecLMConfig(**ckpt["cfg"])
            model = AudioCodecTransformer(cfg, arm=arm).to("cuda")
            model.load_state_dict(ckpt["state_dict"], strict=True)
            res = evaluate_matched_control_speaker_resumption(
                model,
                test_tokens=test_toks,
                test_chapters=test_chaps,
                seq_lengths=seq_lengths,
                n_trials=48,
                seg_len=256,
                device="cuda",
                use_bf16=use_bf16,
            )
            out[arm] = res
            print(f"[resump-eval] {arm}: { {k: v['resumption_gain_nats'] for k, v in res.items()} }", flush=True)
            del model
            torch.cuda.empty_cache()
        wall = round(time.time() - t0, 2)
        return {"results": out, "wall_sec": wall, "estimated_h100_usd": round(wall * H100_RATE_PER_SEC, 3)}

    @app.local_entrypoint()
    def modal_main(mode: str = "pilot", arms: str = "all", seed: int = 0) -> None:
        if mode == "arm8_nope_vault":
            t0 = time.time()
            print("[modal-arm8] Checking cached 6-shard MLS Mimi RVQ-0 volume...", flush=True)
            shard_meta = prepare_mls_mimi_shards.remote(n_train_shards=6)
            print(f"[modal-arm8] Shards ready (cached={shard_meta.get('cached')}): train={shard_meta['train_tokens']:,}", flush=True)
            eval_lens = [1024, 4096, 8192]
            arm_res = run_audio_arm_h100.remote(
                "split_ema2_nope_vault_audio", "arm8_nope_vault", shard_meta,
                1908, 1024, 32, 8, [1024, 4096, 8192, 16384], 0, eval_lens, 0, seed, 1450.0,
            )
            out_dir = Path(__file__).resolve().parent / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "mode": "arm8_nope_vault",
                "seed": seed,
                "wall_clock_sec": round(time.time() - t0, 1),
                "estimated_total_usd": arm_res["estimated_h100_usd"],
                "run": arm_res,
            }
            (out_dir / "audio_codec_124m_arm8_nope_vault.json").write_text(json.dumps(payload, indent=2))
            vb = arm_res["voicebank_ood"]
            sp = arm_res["speaker_resumption"]
            sp_vm = arm_res.get("speaker_resumption_vault_mscale") or {}
            ex = arm_res["single_chapter_extrap"]
            ex_vm = arm_res.get("single_chapter_extrap_vault_mscale") or {}
            lines = [
                "# Audio Arm 8 Pre-Flight — `split_ema2_nope_vault_audio` (`hk=0` Strictly Unrotated NoPE)",
                "",
                f"- Params: `{arm_res['params']:,}` (`d_ff_mean={arm_res['d_ff_mean']}`, `layer_dffs={arm_res['layer_dffs']}`)",
                f"- Cost: **`${arm_res['estimated_h100_usd']:.2f}`** | Train: `{arm_res['train_tok_per_sec']:.0f} tok/s` | `16k` Inf: `{arm_res['infer_tok_per_sec_T16384']:.0f} tok/s`",
                f"- MLS Val NLL: `{arm_res['val_id']['nll_nats']:.5f}` | **MLS Test NLL: `{arm_res['test_id']['nll_nats']:.5f}` (`PPL {arm_res['test_id']['ppl']:.2f}`)** (Arm 6 ref: `3.73706`)",
                f"- `16k` Single-Chapter NLL (raw / `+vault_mscale`): **`{ex['T16384']['overall_nll']:.4f}`** / **`{ex_vm.get('T16384', {}).get('overall_nll', float('nan')):.4f}`** (Arm 6 ref: `3.7647`)",
                f"- VoiceBank OOD Tr-NLL (`clean 1.0x / 0.5x / 1.5x / clean+2s / noisy+2s / onset`): "
                f"`{vb['clean_1.0x']['nll_speech_transition']:.4f}` / `{vb['clean_0.5x']['nll_speech_transition']:.4f}` / "
                f"`{vb['clean_1.5x']['nll_speech_transition']:.4f}` / `{vb['clean_pause2s']['nll_speech_transition']:.4f}` / "
                f"`{vb['noisy_pause2s']['nll_speech_transition']:.4f}` (`{vb['noisy_pause2s']['nll_pause_onset']:.4f}`)",
                f"- **Matched-Control Speaker Resumption (raw):** `T1k={sp['T1024']['resumption_gain_nats']:+.4f}` (`{sp['T1024']['win_rate']*100:.0f}%`), "
                f"`T4k={sp['T4096']['resumption_gain_nats']:+.4f}` (`{sp['T4096']['win_rate']*100:.0f}%`), "
                f"**`T8k={sp['T8192']['resumption_gain_nats']:+.4f}` (`{sp['T8192']['win_rate']*100:.0f}%`)** (Arm 6 ref: `+0.0001`, FoX ref: `+0.0024`, RoPE ref: `+0.0083`)",
                f"- **Matched-Control Speaker Resumption (`+vault_mscale`):** `T1k={sp_vm.get('T1024', {}).get('resumption_gain_nats', 0.0):+.4f}`, "
                f"`T4k={sp_vm.get('T4096', {}).get('resumption_gain_nats', 0.0):+.4f}`, "
                f"**`T8k={sp_vm.get('T8192', {}).get('resumption_gain_nats', 0.0):+.4f}`**",
            ]
            md = "\n".join(lines) + "\n"
            (out_dir / "audio_codec_124m_arm8_nope_vault.md").write_text(md)
            print("\n" + md)
            return

        if mode == "closure":
            closure_arms = (
                ["split_ema2_linear_audio", "decoupled_ema_rot_linear_forget"]
                if arms == "all"
                else [a.strip() for a in arms.split(",") if a.strip()]
            )
            t0 = time.time()
            print("[modal-closure] Checking cached 6-shard MLS Mimi RVQ-0 volume...", flush=True)
            shard_meta = prepare_mls_mimi_shards.remote(n_train_shards=6)
            print(f"[modal-closure] Shards ready (cached={shard_meta.get('cached')}): train={shard_meta['train_tokens']:,}", flush=True)

            # Launch Arms 6 & 7 training + cached Arms 1..5 speaker-resumption eval concurrently!
            eval_lens = [1024, 4096, 8192]
            existing_5 = ["standard_rope", "cd_rope_causal", "fox_dekker_scalar", "helical_gqa_v21", "helical_gqa_v21_deadzone"]
            resump_call = eval_cached_speaker_resumption_h100.spawn(existing_5, shard_meta, eval_lens, seed)

            jobs = [
                (arm, "closure", shard_meta, 1908, 1024, 32, 8, [1024, 4096, 8192, 16384], 0, eval_lens, 0, seed, 1450.0)
                for arm in closure_arms
            ]
            print(f"[modal-closure] Launching {len(jobs)} parallel H100 closure arms ({closure_arms}) + 5-ckpt resumption eval...", flush=True)
            new_runs = list(run_audio_arm_h100.starmap(jobs))
            resump_payload = resump_call.get()

            # Merge with local 5-arm pilot results into complete 7-arm closure bundle
            out_dir = Path(__file__).resolve().parent / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            pilot_json = out_dir / "audio_codec_124m_pilot.json"
            merged_runs: List[Dict[str, Any]] = []
            if pilot_json.exists():
                prev = json.loads(pilot_json.read_text())
                for r in prev.get("runs", []):
                    r_copy = copy.deepcopy(r)
                    if r_copy["arm"] in resump_payload["results"]:
                        r_copy["speaker_resumption"] = resump_payload["results"][r_copy["arm"]]
                    merged_runs.append(r_copy)
            merged_runs.extend(new_runs)

            closure_usd = round(sum(r["estimated_h100_usd"] for r in new_runs) + resump_payload["estimated_h100_usd"], 2)
            gates_c = score_closure_gates(merged_runs)
            payload = {
                "mode": "7arm_closure",
                "seed": seed,
                "wall_clock_sec": round(time.time() - t0, 1),
                "estimated_total_usd": closure_usd,
                "resumption_eval_usd": resump_payload["estimated_h100_usd"],
                "runs": merged_runs,
                "prereg_gates": gates_c,
            }
            (out_dir / "audio_codec_124m_7arm_closure.json").write_text(json.dumps(payload, indent=2))
            md = format_markdown_summary(payload)
            (out_dir / "audio_codec_124m_7arm_closure.md").write_text(md)
            print("\n" + md)
            return

        selected = list(VALID_AUDIO_ARMS[:5]) if arms == "all" else [a.strip() for a in arms.split(",") if a.strip()]
        if mode == "smoke":
            # ~$0.25 total H100 sanity check (reuses cached 6-shard Volume!)
            n_shards = 6
            steps = 20
            seq_len = 1024
            micro_bs = 32
            grad_accum = 2
            extrap_lens = [1024, 4096, 8192, 16384]
            probe_steps = 20
            probe_lens = [1024, 4096, 8192]
            n_eval_probe = 16
            max_arm_sec = 300.0
        elif mode == "pilot":
            # Full pre-registered 500.17M-token / arm 124M pilot (hard cap <= $12.00 total)
            n_shards = 6
            steps = 1908          # 1908 * (32 * 8) * 1024 = 500,170,752 tokens!
            seq_len = 1024
            micro_bs = 32
            grad_accum = 8
            extrap_lens = [1024, 4096, 8192, 16384]
            probe_steps = 250
            probe_lens = [1024, 4096, 8192]
            n_eval_probe = 64
            max_arm_sec = 1850.0  # <= $2.20/arm -> <= $11.00 worst-case GPU ceiling
        else:
            raise ValueError(f"Unknown mode={mode!r}; expected 'smoke', 'pilot', or 'closure'")

        t0 = time.time()
        print(f"[modal] Preparing MLS Mimi RVQ-0 shards (n_train_shards={n_shards})...", flush=True)
        shard_meta = prepare_mls_mimi_shards.remote(n_train_shards=n_shards)
        print(
            f"[modal] Shards ready (cached={shard_meta.get('cached')}): "
            f"train={shard_meta['train_tokens']:,}, val={shard_meta['val_tokens']:,}, test={shard_meta['test_tokens']:,}",
            flush=True,
        )

        jobs = [
            (arm, mode, shard_meta, steps, seq_len, micro_bs, grad_accum, extrap_lens, probe_steps, probe_lens, n_eval_probe, seed, max_arm_sec)
            for arm in selected
        ]
        print(f"[modal] Launching {len(jobs)} parallel H100 arms ({selected}) for mode={mode}...", flush=True)
        runs = list(run_audio_arm_h100.starmap(jobs))

        wall_sec = round(time.time() - t0, 1)
        tot_usd = round(sum(r["estimated_h100_usd"] for r in runs), 2)
        gates = score_prereg_gates(runs)
        payload = {
            "mode": mode,
            "seed": seed,
            "wall_clock_sec": wall_sec,
            "estimated_total_usd": tot_usd,
            "shard_meta": {k: v for k, v in shard_meta.items() if k != "test_chapters"},
            "runs": runs,
            "prereg_gates": gates,
        }

        out_dir = Path(__file__).resolve().parent / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"audio_codec_124m_{mode}.json"
        md_path = out_dir / f"audio_codec_124m_{mode}.md"
        json_path.write_text(json.dumps(payload, indent=2))
        md = format_markdown_summary(payload)
        md_path.write_text(md)
        if mode == "pilot":
            (Path(__file__).resolve().parent / "SUMMARY_AUDIO_CODEC_124M.md").write_text(md)
        print("\n" + md)


def run_local_smoke() -> None:
    """Zero-cost local CPU end-to-end verification across all 7 arms."""
    rng = np.random.default_rng(0)
    train_toks = rng.integers(0, MIMI_VOCAB, size=4096, dtype=np.uint16)
    val_toks = rng.integers(0, MIMI_VOCAB, size=1024, dtype=np.uint16)
    test_toks = rng.integers(0, MIMI_VOCAB, size=2048, dtype=np.uint16)
    test_wb = (rng.random(2048) < 0.2).astype(np.uint8)
    test_chaps = [(0, 400), (410, 820), (830, 1240), (1250, 1950)]
    vb_npz = np.load(LOCAL_VB_NPZ)
    vb_bundle = {k: vb_npz[k][:256] for k in vb_npz.files}

    cfg = AudioCodecLMConfig(
        vocab_size=PADDED_VOCAB,
        d_model=256,
        n_heads=2,
        n_kv_heads=2,
        n_layers=3,
        base_d_ff=256,
        d_gate=16,
        rope_base=10_000.0,
    )
    runs = []
    t0 = time.time()
    for arm in VALID_AUDIO_ARMS:
        r = train_and_evaluate_audio_arm(
            arm=arm,
            cfg=cfg,
            train_tokens=train_toks,
            val_tokens=val_toks,
            test_tokens=test_toks,
            test_chapters=test_chaps,
            test_word_bounds=test_wb,
            vb_bundle=vb_bundle,
            steps=4,
            seq_len=64,
            micro_batch_size=2,
            grad_accum=1,
            eval_extrap_lengths=[64, 128, 256],
            probe_steps=0 if arm in ("split_ema2_linear_audio", "decoupled_ema_rot_linear_forget") else 4,
            probe_eval_lengths=[64, 128],
            n_eval_probe=4,
            seed=0,
            device="cpu",
            max_arm_seconds=None,
            checkpoint_path=None,
        )
        runs.append(r)

    payload = {
        "mode": "local_smoke_7arm",
        "wall_clock_sec": round(time.time() - t0, 1),
        "estimated_total_usd": 0.0,
        "runs": runs,
        "prereg_gates": score_closure_gates(runs),
    }
    print("\n" + format_markdown_summary(payload))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()
    if args.local_smoke:
        run_local_smoke()
