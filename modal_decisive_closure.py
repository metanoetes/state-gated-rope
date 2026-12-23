"""Decisive Architecture & Reviewer-Confound Closure Suite on Modal H100.

Resolves every remaining architectural decision and reviewer confound at 124M BPE scale:
1. Trains 3 parameter-matched `500M`-token (`7,630` steps, `seed=0`, `123.59M` params) unified clock candidates
   in parallel on 3x H100, saving pure unprobed `bf16` checkpoints strictly before the 400-step KV probe:
   - `v21_floor_dekker_60_4` (`d_ff = 2928`): Co-indexed descending `gamma_h`, ascending `lambda_h`, smooth `1e-3`
     `S_{t-1}` norm, and unclamped `v2.1` syntactic floor `g_{t,h} = eps_h + (1 - eps_h) * tanh(kappa_h * novelty)`.
   - `hybrid_dekker_60_4` (`d_ff = 2922`): `+1`-row hybrid gate `g_{t,h} = sigmoid(a_h * novelty + w_h^T x_t + b_h)`
     combining explicit EMA cosine novelty with contextualized residual token projections.
   - `split_ema2_unary10_dekker_60_4` (`d_ff = 3082`): Split-depth clocking — Layers `0..1` use `v21_floor` EMA
     cosine-novelty clocks while Layers `2..11` use `1`-float/head residual linear clocks `sigmoid(w_h^T x_t + b_h)`
     (`5.2x` smaller recurrent KV decode state, `>100%` baseline MLP width).
2. Audits ALL 9 saved pure unprobed `124M` checkpoints (`standard_rope`, `fox_dekker_scalar`, `fixed_spiral_62_2`,
   `unary_spiral_dekker_60_4`, `v2_spiral_62_2`, `v2_spiral_dekker_60_4`, plus the 3 new unified arms) on:
   - Full `5.0M`-token disjoint `FineWeb-Edu` validation shard, `WikiText-103` test, and OpenAI `LAMBADA`.
   - Fixed GPT-2 BPE stratified `1.84M`-token Python code & true leading-indentation audit (scoring the exact first
     code token on lines indented `>= 8` and `>= 12` spaces, plus `>= 4` and `>= 8` repeated BPE runs).
   - `bf16` prefill-vs-decode agreement and `CUDAGraph` `T = 1` KV-cached decode throughput (`B = 1` and `B = 32`).
   - Zero-shot `4k`, `8k`, `16k` per-position language modeling extrapolation (`stream` & contiguous `single_doc`).
   - **Frozen-Clock Format-Alignment Probe + Extreme `1k / 4k / 8k / 16k` Multi-Key KV-Overwrite & Untouched Recall**:
     Freezes 100% of clock/gate/decay parameters (`ema_gate`, `unary_gate`, `fox_gate`, `spiral_eta`) at their pure
     `FineWeb-Edu` pretrained values during the 400-step format probe (`T <= 1024`), then evaluates prose & boilerplate
     overwritten and untouched early-fact recall out to `T = 16,384` (`16x`), including `standard_rope + static YaRN`
     and `standard_rope + true Dynamic-YaRN`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))
if (_REPO_DIR / ".modal.toml").exists():
    os.environ.setdefault("MODAL_CONFIG_PATH", str(_REPO_DIR / ".modal.toml"))

import numpy as np
import torch
import torch.nn.functional as F

from bpe_124m import CausalBPETransformer, ScaleLMConfig, build_bpe_kv_overwrite_batch
from modal_fineweb_124m import (
    H100_RATE_PER_SEC,
    evaluate_bpe_long_context_kv,
    evaluate_per_position_lm_loss,
    train_and_evaluate_bpe_arm,
)

NEW_UNIFIED_ARMS = [
    "v21_floor_dekker_60_4",
    "hybrid_dekker_60_4",
    "split_ema2_unary10_dekker_60_4",
]

ALL_9_ARMS = [
    "standard_rope",
    "fox_dekker_scalar",
    "fixed_spiral_62_2",
    "unary_spiral_dekker_60_4",
    "v2_spiral_62_2",
    "v2_spiral_dekker_60_4",
    "v21_floor_dekker_60_4",
    "hybrid_dekker_60_4",
    "split_ema2_unary10_dekker_60_4",
]


def _load_saved_checkpoint(ckpt_path: Path, device: str, dtype: torch.dtype | None = None) -> CausalBPETransformer:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ScaleLMConfig(**payload["cfg"])
    model = CausalBPETransformer(cfg, arm=payload["arm"])
    model.load_state_dict(payload["state_dict"], strict=True)
    target_dt = dtype if dtype is not None else (torch.bfloat16 if device.startswith("cuda") else torch.float32)
    return model.to(device=device, dtype=target_dt).eval()


def build_bpe_indentation_tables(enc: Any, eot_token: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute token-level newline, pure-whitespace, and leading-space column tables for GPT-2 BPE.

    Correctly handles GPT-2 BPE merging the final leading space into the first code token on a line
    (e.g., 8-space Python indent `'        return'` -> seven `' '` tokens `220` + `' return'` with 1 leading space).
    """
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

        # Leading whitespace before any non-ws or newline (used when this token is the predicted target y[t])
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
                # Check that the first non-ws character occurs before any embedded newline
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
        else:
            if set(s) <= ws_chars:
                tail_is_pure_ws[tid] = True
                tail_ws_cols[tid] = len(s.replace("\r", "").expandtabs(4))

    return has_nl, tail_is_pure_ws, tail_ws_cols, starts_code, leading_ws_cols


def stratify_code_losses_numpy(
    xs: np.ndarray,
    ys: np.ndarray,
    tok_losses: np.ndarray,
    tables: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> Dict[str, float | int]:
    """Accumulate stratified NLL sums & counts across true Python indentation and BPE repetition runs."""
    has_nl, tail_is_pure_ws, tail_ws_cols, starts_code, leading_ws_cols = tables
    B, T = xs.shape

    ind8_sum, ind8_cnt = 0.0, 0
    ind12_sum, ind12_cnt = 0.0, 0
    rep4_sum, rep4_cnt = 0.0, 0
    rep8_sum, rep8_cnt = 0.0, 0

    for bi in range(B):
        row = xs[bi]
        yrow = ys[bi]
        lrow = tok_losses[bi]
        # Start of chunk is unknown mid-line unless preceded by newline; wait for first newline for clean indent count
        at_line_start = False
        line_ws_cols = 0
        run_len = 1

        for t in range(T):
            tid = int(row[t])
            if t > 0 and tid == int(row[t - 1]):
                run_len += 1
            else:
                run_len = 1

            if has_nl[tid]:
                if tail_is_pure_ws[tid]:
                    at_line_start = True
                    line_ws_cols = int(tail_ws_cols[tid])
                else:
                    at_line_start = False
                    line_ws_cols = 0
            elif at_line_start:
                if tail_is_pure_ws[tid]:
                    line_ws_cols += int(tail_ws_cols[tid])
                else:
                    at_line_start = False
                    line_ws_cols = 0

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
        "ind8_sum": ind8_sum,
        "ind8_cnt": ind8_cnt,
        "ind12_sum": ind12_sum,
        "ind12_cnt": ind12_cnt,
        "rep4_sum": rep4_sum,
        "rep4_cnt": rep4_cnt,
        "rep8_sum": rep8_sum,
        "rep8_cnt": rep8_cnt,
    }


@torch.no_grad()
def _eval_full_disjoint_shard(
    model: CausalBPETransformer,
    tokens: np.ndarray,
    seq_len: int,
    device: str,
) -> Dict[str, float]:
    model.eval()
    n_chunks = (len(tokens) - 1) // seq_len
    nll_sum = 0.0
    tok_count = 0
    bs = 32 if device.startswith("cuda") else 4
    use_amp = device.startswith("cuda")
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else torch.autocast(device_type="cpu", enabled=False)
    for i in range(0, n_chunks, bs):
        b_end = min(n_chunks, i + bs)
        xs = np.stack([tokens[c * seq_len : (c + 1) * seq_len] for c in range(i, b_end)]).astype(np.int64)
        ys = np.stack([tokens[c * seq_len + 1 : (c + 1) * seq_len + 1] for c in range(i, b_end)]).astype(np.int64)
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        with amp_ctx:
            logits, _, _ = model(x, targets=y)
            nll_sum += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
        tok_count += ys.size
    mean_nll = nll_sum / max(1, tok_count)
    return {
        "nll_nats": round(mean_nll, 4),
        "ppl": round(math.exp(min(20.0, mean_nll)), 3),
        "n_tokens": int(tok_count),
    }


@torch.no_grad()
def _eval_structured_code_stratified_fixed(
    model: CausalBPETransformer,
    code_tokens: np.ndarray,
    tables: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    seq_len: int,
    device: str,
    max_chunks: int = 1800,
) -> Dict[str, Any]:
    model.eval()
    n_chunks = min(max_chunks, (len(code_tokens) - 1) // seq_len)
    bs = 16 if device.startswith("cuda") else 2
    use_amp = device.startswith("cuda")
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else torch.autocast(device_type="cpu", enabled=False)

    total_nll = 0.0
    total_cnt = 0
    agg = {
        "ind8_sum": 0.0,
        "ind8_cnt": 0,
        "ind12_sum": 0.0,
        "ind12_cnt": 0,
        "rep4_sum": 0.0,
        "rep4_cnt": 0,
        "rep8_sum": 0.0,
        "rep8_cnt": 0,
    }

    for i in range(0, n_chunks, bs):
        b_end = min(n_chunks, i + bs)
        xs = np.stack([code_tokens[c * seq_len : (c + 1) * seq_len] for c in range(i, b_end)]).astype(np.int64)
        ys = np.stack([code_tokens[c * seq_len + 1 : (c + 1) * seq_len + 1] for c in range(i, b_end)]).astype(np.int64)
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        with amp_ctx:
            logits, _, _ = model(x, targets=y)
            tok_losses = (
                F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none")
                .view(b_end - i, seq_len)
                .cpu()
                .numpy()
            )
        total_nll += float(tok_losses.sum())
        total_cnt += int(tok_losses.size)
        part = stratify_code_losses_numpy(xs, ys, tok_losses, tables)
        for k, v in part.items():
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
        "code_after_rep4_bpe_tokens": int(agg["rep4_cnt"]),
        "code_after_rep8_bpe_nll": round(float(agg["rep8_sum"]) / max(1, int(agg["rep8_cnt"])), 4),
        "code_after_rep8_bpe_tokens": int(agg["rep8_cnt"]),
        "code_total_tokens": total_cnt,
    }


@torch.no_grad()
def _eval_lambada_openai(model: CausalBPETransformer, enc: Any, rows: List[str], device: str) -> Dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    nll_sum = 0.0
    tok_count = 0
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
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
        with amp_ctx:
            logits, _, _ = model(x, targets=y)
        target_logits = logits[0, -k_len:, :].float()
        target_y = y[0, -k_len:]
        nll_sum += F.cross_entropy(target_logits, target_y, reduction="sum").item()
        if torch.equal(target_logits.argmax(dim=-1), target_y):
            correct += 1
        total += 1
        tok_count += k_len
    return {
        "lambada_acc": round(correct / max(1, total), 4),
        "lambada_ppl": round(math.exp(min(20.0, nll_sum / max(1, tok_count))), 3),
    }


@torch.no_grad()
def _check_bf16_prefill_vs_decode_agreement(model: CausalBPETransformer, val_tokens: np.ndarray, device: str) -> Dict[str, float]:
    model.eval()
    seq = torch.from_numpy(np.asarray(val_tokens[:256], dtype=np.int64)).unsqueeze(0).to(device)
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    with amp_ctx:
        full_logits, _, _ = model(seq, targets=seq)
        cache = model.init_kv_cache(1, 256, device=device, dtype=torch.bfloat16)
        p_logits = model.forward_with_kv_cache(seq[:, :128], cache, return_all_logits=True)
        steps = [p_logits]
        for t in range(128, 256):
            steps.append(model.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False))
        cat_logits = torch.cat(steps, dim=1)
    diff = (full_logits.float() - cat_logits.float()).abs()
    top1_agree = (full_logits[:, 128:, :].argmax(dim=-1) == cat_logits[:, 128:, :].argmax(dim=-1)).float().mean().item()
    return {
        "bf16_mean_abs_logit_diff": round(float(diff[:, 128:, :].mean().item()), 5),
        "bf16_max_abs_logit_diff": round(float(diff[:, 128:, :].max().item()), 4),
        "bf16_top1_token_agreement": round(float(top1_agree), 4),
    }


@torch.no_grad()
def _benchmark_cudagraph_decode(
    model: CausalBPETransformer,
    batch_size: int,
    prefill_len: int = 1024,
    gen_len: int = 256,
    device: str = "cuda",
) -> Dict[str, float]:
    """Benchmark captured CUDAGraph `T = 1` KV-cached decode tok/s across homogeneous and split-depth clocks."""
    model.eval()
    prompt = torch.randint(0, 50256, (batch_size, prefill_len), device=device)
    next_toks = torch.randint(0, 50256, (batch_size, gen_len), device=device)
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    cg_cache = model.init_kv_cache(batch_size, prefill_len + 8, device=device, dtype=torch.bfloat16)
    with amp_ctx:
        model.forward_with_kv_cache(prompt, cg_cache)
    ema_static = [e.clone() if e is not None else None for e in cg_cache["ema"]]
    clock_static = [c.clone() if c is not None else None for c in cg_cache["clock"]]
    static_tok = next_toks[:, 0:1].clone()

    def _cg_step() -> torch.Tensor:
        cg_cache["pos"] = prefill_len
        cg_cache["ema"] = [e for e in ema_static]
        cg_cache["clock"] = [c for c in clock_static]
        with amp_ctx:
            out = model.forward_with_kv_cache(static_tok, cg_cache)
        for li in range(len(ema_static)):
            if ema_static[li] is not None:
                ema_static[li].copy_(cg_cache["ema"][li])
            if clock_static[li] is not None:
                clock_static[li].copy_(cg_cache["clock"][li])
        return out

    s_warm = torch.cuda.Stream()
    s_warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_warm):
        for _ in range(5):
            _ = _cg_step()
    torch.cuda.current_stream().wait_stream(s_warm)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _ = _cg_step()
    torch.cuda.synchronize()

    t_cg0 = time.perf_counter()
    for _ in range(gen_len):
        g.replay()
    torch.cuda.synchronize()
    dt_cg = max(1e-6, time.perf_counter() - t_cg0)
    return {
        "cudagraph_tok_per_sec": round((batch_size * gen_len) / dt_cg, 1),
        "cudagraph_ms_per_step": round((dt_cg * 1000.0) / gen_len, 3),
    }


CLOCK_PARAM_SUBSTRINGS = (
    "ema_gate",
    "gram_gate",
    "unary_gate",
    "fox_gate",
    "spiral_eta",
    "forget_eta",
)


def freeze_all_clock_and_decay_parameters(model: CausalBPETransformer) -> Dict[str, int]:
    """Freeze 100% of clock, gate, and helical decay parameters so format probes cannot adapt clocks."""
    frozen_params = 0
    trainable_params = 0
    for name, p in model.named_parameters():
        if any(k in name for k in CLOCK_PARAM_SUBSTRINGS):
            p.requires_grad_(False)
            frozen_params += p.numel()
        else:
            p.requires_grad_(True)
            trainable_params += p.numel()
    return {"frozen_clock_params": frozen_params, "trainable_backbone_params": trainable_params}


def run_frozen_clock_probe_and_long_kv_eval(
    unprobed_model: CausalBPETransformer,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    cue_bundle: Dict[str, List[int]],
    probe_steps: int = 400,
    seq_len: int = 1024,
    micro_batch_size: int = 32,
    eval_seq_lengths: Sequence[int] = (1024, 4096, 8192, 16384),
    n_eval_kv: int = 128,
    device: str = "cuda",
) -> Tuple[CausalBPETransformer, Dict[str, Any]]:
    """Clone pure unprobed model in fp32 master weights, freeze all clock/helix params, run 400-step T<=1024 probe, and eval 1k..16k."""
    m_probe = CausalBPETransformer(unprobed_model.cfg, arm=unprobed_model.arm).to(device=device, dtype=torch.float32)
    m_probe.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in unprobed_model.state_dict().items()}, strict=True)
    freeze_info = freeze_all_clock_and_decay_parameters(m_probe)

    # Snapshot frozen clock tensors to assert bitwise zero drift after 400 steps!
    clock_snap = {
        name: p.detach().clone()
        for name, p in m_probe.named_parameters()
        if any(k in name for k in CLOCK_PARAM_SUBSTRINGS)
    }

    decay_params = [p for p in m_probe.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in m_probe.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=2e-4,
        betas=(0.9, 0.95),
        fused=device.startswith("cuda"),
    )

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )

    rng = np.random.default_rng(7777)
    max_start = max(1, len(train_tokens) - seq_len - 2)
    short_probe_cutoff = int(0.375 * probe_steps)
    m_probe.train()

    for p_step in range(1, probe_steps + 1):
        opt.zero_grad(set_to_none=True)
        starts = rng.integers(0, max_start, size=max(1, micro_batch_size // 2))
        x_lm = torch.from_numpy(np.stack([train_tokens[s : s + seq_len] for s in starts]).astype(np.int64)).to(device)
        y_lm = torch.from_numpy(np.stack([train_tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)).to(device)

        f_mode = "prose" if (p_step % 2 == 1) else "boilerplate"
        q_split = "overwritten" if (p_step % 3 != 0) else "untouched"
        if p_step <= short_probe_cutoff and seq_len >= 256:
            p_seq_len, p_updates = 256, 4
        else:
            p_seq_len, p_updates = seq_len, 10

        x_kv, y_kv, _ = build_bpe_kv_overwrite_batch(
            filler_tokens=train_tokens,
            key_tokens=cue_bundle["keys"],
            val_tokens=cue_bundle["vals"],
            cue_prefix=cue_bundle["prefix"],
            cue_assign=cue_bundle["assign"],
            cue_query=cue_bundle["query"],
            batch_size=max(1, micro_batch_size // 2),
            target_seq_len=p_seq_len,
            n_keys=8,
            n_updates=p_updates,
            filler_mode=f_mode,
            query_split=q_split,
            rng=rng,
            device=device,
        )
        with amp_ctx:
            _, loss_lm, _ = m_probe(x_lm, targets=y_lm)
            logits_kv, _, _ = m_probe(x_kv)
            loss_kv = F.cross_entropy(logits_kv[:, -1, :], y_kv)
            assert loss_lm is not None
            total_probe_loss = 0.5 * loss_lm + 0.5 * loss_kv
        total_probe_loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in m_probe.parameters() if p.requires_grad], 1.0)
        opt.step()

    # Verify bitwise zero drift on every frozen clock/decay parameter
    for name, snap in clock_snap.items():
        cur_p = dict(m_probe.named_parameters())[name]
        max_drift = float((cur_p.detach() - snap).abs().max().item())
        assert max_drift == 0.0, f"Frozen clock parameter {name} drifted by {max_drift}!"

    m_probe.eval()
    if use_bf16:
        m_probe = m_probe.to(dtype=torch.bfloat16)

    kv_res = evaluate_bpe_long_context_kv(
        m_probe,
        val_tokens=val_tokens,
        cue_bundle=cue_bundle,
        seq_lengths=eval_seq_lengths,
        batch_size=max(2, micro_batch_size // 2),
        n_eval=n_eval_kv,
        device=device,
        use_bf16=use_bf16,
    )
    return m_probe, {**freeze_info, **kv_res}


# ---------------------------------------------------------------------------
# Modal Cloud Functions
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False

if HAS_MODAL:
    app = modal.App("state-gated-rope-decisive-closure")
    data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "datasets", "numpy", "huggingface_hub")
        .add_local_python_source("bpe_124m")
        .add_local_python_source("modal_fineweb_124m")
    )

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=7200)
    def run_decisive_500m_arm(arm: str, seed: int = 0, max_arm_seconds: float = 2400.0) -> Dict[str, Any]:
        """Train one unified 124M arm (`500M` tokens, `7,630` steps) on H100 and save pure unprobed bf16 checkpoint."""
        data_vol.reload()
        cache_dir = Path("/cache/fineweb_edu_gpt2")
        train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        cues = json.loads((cache_dir / "cues_meta.json").read_text())

        cfg = ScaleLMConfig(
            vocab_size=50304,
            d_model=768,
            n_heads=12,
            n_layers=12,
            base_d_ff=3072,
            rope_base=10000.0,
            d_gate_ema=32,
            d_gate_gram=8,
            param_match=True,
        )
        ckpt_path = Path(f"/cache/checkpoints/{arm}_124m_7630steps_s{seed}.pt")
        res = train_and_evaluate_bpe_arm(
            arm=arm,
            cfg=cfg,
            train_tokens=train_mm,
            val_tokens=val_mm,
            cue_bundle=cues,
            boundary_token_ids=cues["boundary_tokens"],
            steps=7630,
            probe_steps=400,
            seq_len=1024,
            micro_batch_size=32,
            grad_accum=2,
            eval_seq_lengths=(1024, 2048, 4096),
            n_eval_kv=256,
            seed=seed,
            device="cuda",
            max_arm_seconds=max_arm_seconds,
            checkpoint_path=ckpt_path,
        )
        data_vol.commit()
        return res

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=5400)
    def run_decisive_9ckpt_audit() -> Dict[str, Any]:
        """Run unified 9-checkpoint audit: fixed Python indent, CUDAGraph decode, 4k-16k PPL, and Frozen-Clock 1k-16k KV recall."""
        import tiktoken
        from datasets import load_dataset

        t0 = time.time()
        data_vol.reload()
        cache_dir = Path("/cache/fineweb_edu_gpt2")
        train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        cues = json.loads((cache_dir / "cues_meta.json").read_text())

        enc = tiktoken.get_encoding("gpt2")
        indent_tables = build_bpe_indentation_tables(enc, enc.eot_token)

        lambada_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)

        ckpt_dir = Path("/cache/checkpoints")
        per_model: Dict[str, Any] = {}
        horizon_new: Dict[str, Dict[str, Any]] = {"T4096": {}, "T8192": {}, "T16384": {}}
        frozen_kv_1k_16k: Dict[str, Any] = {}
        decode_speed: Dict[str, Any] = {}

        for a in ALL_9_ARMS:
            p = ckpt_dir / f"{a}_124m_7630steps_s0.pt"
            if not p.exists():
                print(f"[WARN] Checkpoint missing: {p}", flush=True)
                continue
            t_arm = time.time()
            m = _load_saved_checkpoint(p, "cuda")
            m.set_rope_scaling("none", 1024)

            # 1. Fixed Python code & true indentation audit across ALL 9 checkpoints
            code_res = _eval_structured_code_stratified_fixed(m, code_mm, indent_tables, 1024, "cuda")

            # 2. Full 5M FineWeb, WikiText-103, LAMBADA, bf16 KV decode equivalence
            fw5m = _eval_full_disjoint_shard(m, val_mm, 1024, "cuda")
            wt = _eval_full_disjoint_shard(m, wt_tokens, 1024, "cuda")
            lam = _eval_lambada_openai(m, enc, lambada_rows, "cuda")
            bf16_kv = _check_bf16_prefill_vs_decode_agreement(m, val_mm, "cuda")

            # 3. CUDAGraph T=1 KV-cached decode tok/s (B=1 and B=32, 1024 prefill + 256 steps)
            dec_b1 = _benchmark_cudagraph_decode(m, batch_size=1, prefill_len=1024, gen_len=256, device="cuda")
            dec_b32 = _benchmark_cudagraph_decode(m, batch_size=32, prefill_len=1024, gen_len=256, device="cuda")
            decode_speed[a] = {"B1": dec_b1, "B32": dec_b32}

            per_model[a] = {
                "d_ff": m.d_ff,
                "params": m.count_parameters(),
                "fineweb_full_5M_nll": fw5m["nll_nats"],
                "fineweb_full_5M_ppl": fw5m["ppl"],
                "wikitext103_nll": wt["nll_nats"],
                "wikitext103_ppl": wt["ppl"],
                **lam,
                **code_res,
                **bf16_kv,
                "cudagraph_B1_tok_s": dec_b1["cudagraph_tok_per_sec"],
                "cudagraph_B32_tok_s": dec_b32["cudagraph_tok_per_sec"],
            }

            # 4. Unprobed 4k/8k/16k per-position LM cross-entropy on the 3 new unified checkpoints
            if a in NEW_UNIFIED_ARMS:
                for T_ext, n_seqs, bs in [(4096, 128, 4), (8192, 64, 2), (16384, 32, 1)]:
                    horizon_new[f"T{T_ext}"][a] = evaluate_per_position_lm_loss(
                        m, val_mm, seq_len=T_ext, batch_size=bs, n_seqs=n_seqs, device="cuda", use_bf16=True
                    )

            # 5. Frozen-Clock 400-step format probe + extreme 1k / 4k / 8k / 16k KV-overwrite & untouched recall!
            m_probed, f_kv = run_frozen_clock_probe_and_long_kv_eval(
                unprobed_model=m,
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
            frozen_kv_1k_16k[a] = f_kv

            # Also evaluate static YaRN and true Dynamic-YaRN on the frozen-probed standard_rope model across 4k/8k/16k!
            if a == "standard_rope":
                for label, smode in [
                    ("standard_rope_static_yarn", "yarn"),
                    ("standard_rope_true_dynamic_yarn", "true_dynamic_yarn"),
                ]:
                    m_probed.set_rope_scaling(smode, 1024)
                    frozen_kv_1k_16k[label] = evaluate_bpe_long_context_kv(
                        m_probed,
                        val_tokens=val_mm,
                        cue_bundle=cues,
                        seq_lengths=(4096, 8192, 16384),
                        batch_size=16,
                        n_eval=128,
                        device="cuda",
                        use_bf16=True,
                    )
                m_probed.set_rope_scaling("none", 1024)

            del m_probed, m
            torch.cuda.empty_cache()
            print(
                f"[audit] finished {a} in {time.time() - t_arm:.1f}s: "
                f"FW5M={per_model[a]['fineweb_full_5M_nll']:.4f}, "
                f"Py={per_model[a]['code_all_nll']:.4f} (ind8={per_model[a]['code_first_tok_indent8_nll']:.4f}), "
                f"FrozenKV_16k_prose={f_kv['T16384_prose_overwritten_acc']:.3f}/{f_kv['T16384_prose_untouched_acc']:.3f}",
                flush=True,
            )

        wall = round(time.time() - t0, 2)
        return {
            "audit_wall_sec": wall,
            "estimated_audit_usd": round(wall * H100_RATE_PER_SEC, 3),
            "per_model_benchmarks": per_model,
            "new_arms_horizon_4k_8k_16k": horizon_new,
            "frozen_clock_kv_1k_4k_8k_16k": frozen_kv_1k_16k,
            "decode_speed": decode_speed,
        }


def format_decisive_closure_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# State-Gated RoPE — Decisive 9-Checkpoint Architecture & Confound Closure (`124M` H100)\n")
    lines.append(f"- Total H100 spend for decisive closure: **`${payload['estimated_total_usd']:.2f}`**\n")

    if payload.get("new_500m_runs"):
        lines.append("## 1. 3 New Unified Clock 500M-Token 124M Runs (`seed=0`, `123.59M` Matched Params)\n")
        lines.append("| Arm (`s0`, `500M` tok) | Params | `d_ff` | Val Loss (`1.31M`) | `T=1024` tok/s | `T=4096` tok/s | `T=4096` Unfrozen Prose Over/Unt. | `T=4096` Boiler Over/Unt. |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in payload["new_500m_runs"]:
            kv = r["kv_long_context"]
            tp = r["throughput"]
            lines.append(
                f"| `{r['arm']}` | `{r['params']:,d}` | `{r['d_ff']}` | `{r['lm_metrics']['val_loss_nats']:.4f}` | "
                f"`{tp['tok_per_sec_T1024']:,.0f}` | `{tp['tok_per_sec_T4096']:,.0f}` | "
                f"`{kv['T4096_prose_overwritten_acc']:.3f} / {kv['T4096_prose_untouched_acc']:.3f}` | "
                f"`{kv['T4096_boilerplate_overwritten_acc']:.3f} / {kv['T4096_boilerplate_untouched_acc']:.3f}` |"
            )
        lines.append("")

    audit = payload["decisive_audit"]
    pm = audit["per_model_benchmarks"]
    lines.append("## 2. Unified 9-Checkpoint Benchmark (Full `5.0M` FineWeb, `WikiText-103`, `LAMBADA`, Fixed Python Indentation, `CUDAGraph` Decode)\n")
    lines.append(
        "| Model (`s0` unprobed) | `d_ff` | Full `5M` FW NLL (`PPL`) | `WikiText-103` (`PPL`) | `LAMBADA` Acc (`PPL`) | "
        "Python All NLL (`PPL`) | 1st-Tok `>=8`-Indent NLL | 1st-Tok `>=12`-Indent NLL | `>=4` Repeat NLL | `CUDAGraph` `B=1 / B=32` (`tok/s`) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a, d in pm.items():
        lines.append(
            f"| `{a}` | `{d['d_ff']}` | `{d['fineweb_full_5M_nll']:.4f}` (`{d['fineweb_full_5M_ppl']:.2f}`) | "
            f"`{d['wikitext103_nll']:.4f}` (`{d['wikitext103_ppl']:.2f}`) | "
            f"`{d['lambada_acc']:.4f}` (`{d['lambada_ppl']:.1f}`) | "
            f"`{d['code_all_nll']:.4f}` (`{d['code_all_ppl']:.2f}`) | "
            f"`{d['code_first_tok_indent8_nll']:.4f}` (`n={d['code_first_tok_indent8_tokens']}`) | "
            f"`{d['code_first_tok_indent12_nll']:.4f}` (`n={d['code_first_tok_indent12_tokens']}`) | "
            f"`{d['code_after_rep4_bpe_nll']:.4f}` | "
            f"`{d['cudagraph_B1_tok_s']:.0f} / {d['cudagraph_B32_tok_s']:.0f}` |"
        )
    lines.append("")

    lines.append("## 3. Frozen-Clock Format Probe: Multi-Key KV-Overwrite & Untouched Early-Fact Recall (`1k -> 4k -> 8k -> 16k`)\n")
    lines.append("*(100% of clock/gate/helical parameters frozen at pure `FineWeb-Edu` pretrained weights during the 400-step `T<=1024` format probe!)*\n")
    lines.append("| Model (Frozen Clock) | `1k` Prose Over/Unt. | `4k` (`4x`) Prose Over/Unt. | `8k` (`8x`) Prose Over/Unt. | `16k` (`16x`) Prose Over/Unt. | `16k` Boiler Over/Unt. |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for a, fk in audit["frozen_clock_kv_1k_4k_8k_16k"].items():
        p1 = f"`{fk['T1024_prose_overwritten_acc']:.3f} / {fk['T1024_prose_untouched_acc']:.3f}`" if "T1024_prose_overwritten_acc" in fk else "—"
        p4 = f"`{fk['T4096_prose_overwritten_acc']:.3f} / {fk['T4096_prose_untouched_acc']:.3f}`"
        p8 = f"`{fk['T8192_prose_overwritten_acc']:.3f} / {fk['T8192_prose_untouched_acc']:.3f}`"
        p16 = f"`{fk['T16384_prose_overwritten_acc']:.3f} / {fk['T16384_prose_untouched_acc']:.3f}`"
        b16 = f"`{fk['T16384_boilerplate_overwritten_acc']:.3f} / {fk['T16384_boilerplate_untouched_acc']:.3f}`"
        lines.append(f"| `{a}` | {p1} | {p4} | {p8} | {p16} | {b16} |")
    lines.append("")

    if audit.get("new_arms_horizon_4k_8k_16k"):
        lines.append("## 4. Unprobed Zero-Shot `4k / 8k / 16k` Per-Position Language Modeling Extrapolation (New Unified Arms)\n")
        for tk in ("T4096", "T8192", "T16384"):
            sub = audit["new_arms_horizon_4k_8k_16k"].get(tk, {})
            if not sub:
                continue
            lines.append(f"### `{tk}` (`{int(tk[1:]) // 1024}x` $T_{{\\text{{train}}}}$)\n")
            lines.append("| Method | Stream `Q1` | Stream `Q2` | Stream `Q3` | Stream `Q4` | Contiguous Single-Doc `Q1..Q4` |")
            lines.append("|---|---:|---:|---:|---:|---|")
            for m_name, res in sub.items():
                qm = res["stream_quarter_means_nats"]
                sd = " / ".join(f"{v:.3f}" for v in res["single_doc_quarter_means_nats"]) if "single_doc_quarter_means_nats" in res else "—"
                lines.append(f"| `{m_name}` | `{qm[0]:.4f}` | `{qm[1]:.4f}` | `{qm[2]:.4f}` | `{qm[3]:.4f}` | `{sd}` |")
            lines.append("")

    return "\n".join(lines)


def run_local_smoke() -> None:
    """Verify indentation parser, frozen-clock zero-drift probe, and all 3 unified arms locally on CPU."""
    print("[smoke 1/2] Testing GPT-2 BPE true Python indentation parser...", flush=True)
    try:
        import tiktoken

        enc: Any = tiktoken.get_encoding("gpt2")
        sample_py = (
            "def solve(items):\n"
            "    out = []\n"
            "    for x in items:\n"
            "        if x > 0:\n"
            "            out.append(x * 2)\n"
            "        return out\n"
        )
        toks = np.asarray(enc.encode_ordinary(sample_py), dtype=np.int64)
    except ImportError:
        # Exact GPT-2 BPE tokenization mock (`220` = single space `' '`, final leading space merged into identifier!)
        vocab = {
            0: "def",
            1: " solve",
            2: "(items):",
            3: "\n",
            4: " ",
            5: " out",
            6: " = []",
            7: " for",
            8: " x",
            9: " in",
            10: " items:",
            11: " if",
            12: " > 0:",
            13: ".append(x * 2)",
            14: " return",
            15: "<|endoftext|>",
        }

        class _MockGPT2Enc:
            n_vocab = 16
            eot_token = 15

            def decode(self, ids: List[int]) -> str:
                return "".join(vocab[i] for i in ids)

        enc = _MockGPT2Enc()
        # Mimic exact GPT-2 BPE: 4 spaces = 3x `' '` + `' out'`; 8 spaces = 7x `' '` + `' if'`; 12 spaces = 11x `' '` + `' out'`
        seq_ids = (
            [0, 1, 2, 3]
            + [4] * 3 + [5, 6, 3]
            + [4] * 3 + [7, 8, 9, 10, 3]
            + [4] * 7 + [11, 8, 12, 3]
            + [4] * 11 + [5, 13, 3]
            + [4] * 7 + [14, 5, 3]
        )
        toks = np.asarray(seq_ids, dtype=np.int64)

    tables = build_bpe_indentation_tables(enc, enc.eot_token)
    xs = toks[:-1].reshape(1, -1)
    ys = toks[1:].reshape(1, -1)
    losses = np.ones_like(xs, dtype=np.float32) * 2.5
    st = stratify_code_losses_numpy(xs, ys, losses, tables)
    assert st["ind8_cnt"] == 3, f"Expected 3 lines with >=8-space indent (if, out.append, return), got {st['ind8_cnt']}"
    assert st["ind12_cnt"] == 1, f"Expected 1 line with >=12-space indent (out.append), got {st['ind12_cnt']}"
    assert st["rep4_cnt"] >= 8, f"Expected >=8 repeat-space positions, got {st['rep4_cnt']}"
    assert st["rep8_cnt"] == 4, f"Expected 4 >=8 repeat-space positions on the 12-space line (8,9,10,11), got {st['rep8_cnt']}"
    print(f"      Indentation parser exact: {st}", flush=True)

    print("[smoke 2/2] Testing frozen-clock zero-drift probe & long-KV eval on all 3 unified arms...", flush=True)
    cfg_mini = ScaleLMConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=3, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    rng = np.random.default_rng(42)
    fake_train = rng.integers(5, 180, size=4096, dtype=np.uint16)
    fake_val = rng.integers(5, 180, size=4096, dtype=np.uint16)
    cues = {
        "keys": list(range(180, 192)),
        "vals": list(range(192, 204)),
        "prefix": [210, 211],
        "assign": [212],
        "query": [213, 211],
    }
    for arm in NEW_UNIFIED_ARMS:
        m = CausalBPETransformer(cfg_mini, arm=arm)
        _, res = run_frozen_clock_probe_and_long_kv_eval(
            unprobed_model=m,
            train_tokens=fake_train,
            val_tokens=fake_val,
            cue_bundle=cues,
            probe_steps=3,
            seq_len=160,
            micro_batch_size=4,
            eval_seq_lengths=(160, 320),
            n_eval_kv=8,
            device="cpu",
        )
        assert res["frozen_clock_params"] > 0, f"Expected frozen clock params on {arm}"
        assert "T320_prose_untouched_acc" in res
        print(f"      {arm}: frozen_clock_params={res['frozen_clock_params']}, T320_unt={res['T320_prose_untouched_acc']}", flush=True)
    print("ALL LOCAL SMOKE CHECKS PASSED!", flush=True)


if HAS_MODAL:

    @app.local_entrypoint()
    def main(max_arm_seconds: float = 2400.0, audit_only: bool = False) -> None:
        spent = 0.0
        new_runs: List[Dict[str, Any]] = []

        if not audit_only:
            print(
                f"[1/2] Training 3 unified 124M arms x 500M tokens in parallel on 3x H100 "
                f"(safety timeout={max_arm_seconds/60:.1f} min/arm): {NEW_UNIFIED_ARMS}",
                flush=True,
            )
            call_args = [(a, 0, max_arm_seconds) for a in NEW_UNIFIED_ARMS]
            for res in run_decisive_500m_arm.starmap(call_args):
                new_runs.append(res)
                spent += res["estimated_h100_usd"]
                print(
                    f"      Finished {res['arm']}: val_loss={res['lm_metrics']['val_loss_nats']:.4f}, "
                    f"T1k_tps={res['throughput']['tok_per_sec_T1024']:,.0f} (${res['estimated_h100_usd']:.2f})",
                    flush=True,
                )

        print("[2/2] Running unified 9-checkpoint audit (fixed Python indent, CUDAGraph decode, 4k-16k PPL, Frozen-Clock 1k-16k KV recall)...", flush=True)
        audit = run_decisive_9ckpt_audit.remote()
        spent += audit["estimated_audit_usd"]

        payload = {
            "estimated_total_usd": round(spent, 3),
            "new_500m_runs": new_runs,
            "decisive_audit": audit,
        }
        out_dir = _REPO_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "decisive_closure_124m.json"
        out_md = out_dir / "decisive_closure_124m.md"
        out_json.write_text(json.dumps(payload, indent=2))
        md = format_decisive_closure_md(payload)
        out_md.write_text(md)
        print("\n" + md, flush=True)
        print(f"Saved -> {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()
    if args.local_smoke:
        run_local_smoke()
