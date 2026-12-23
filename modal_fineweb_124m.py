"""Turnkey Modal H100 Runner for 12-Layer / 124M FineWeb-Edu BPE Benchmark.

Fits strictly inside Modal's $30/month free Starter tier:
1. Tokenizes `HuggingFaceFW/fineweb-edu` (`sample-10BT`) on a cheap CPU worker into a persistent
   Modal Volume (`train.bin`, `val.bin`) so zero H100 GPU seconds are wasted on BPE preprocessing.
2. Trains matched 12-layer / 124M-param arms (`standard_rope`, `unary_gated_qk`, `v2_spiral_qkv`,
   `v2_full_qkv`) in `bf16` with FlashAttention on 1x H100, enforcing a hard dollar cap
   (`--max-dollars 24.0` at $4.29/hr H100 rate).
3. Evaluates FineWeb-Edu validation perplexity, wall-clock `tokens/sec` (`T=1024` & `T=4096`),
   12-layer clock hierarchy & boundary correlation, and real-prose long-context KV-overwrite
   extrapolation (`T = 1024, 2048, 4096`).

Usage:
  # Local verification smoke test (no Modal account or GPU needed):
  python3 modal_fineweb_124m.py --local-smoke

  # Cloud H100 quick pilot (~$1.50 of free $30 credit, ~20 min):
  modal run modal_fineweb_124m.py --mode pilot

  # Cloud H100 full pre-registered 124M confirmatory sweep (~$19-$22 of free $30 credit):
  modal run modal_fineweb_124m.py --mode confirmatory
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from bpe_124m import (
    CausalBPETransformer,
    ScaleLMConfig,
    build_bpe_kv_overwrite_batch,
    summarize_deep_clock_hierarchy,
)

H100_RATE_PER_SEC = 4.29 / 3600.0  # Modal H100 ~$4.29/hr


# ---------------------------------------------------------------------------
# Shared Training, Throughput, and Real-Prose Long-Context Evaluation Engine
# ---------------------------------------------------------------------------


def benchmark_throughput_tok_per_sec(
    model: CausalBPETransformer,
    seq_len: int,
    batch_size: int,
    device: str,
    use_bf16: bool,
    n_warmup: int = 3,
    n_iters: int = 8,
) -> float:
    """Measure end-to-end forward + backward tokens/sec at `seq_len`."""
    model.train()
    x = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len), device=device)
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )

    for _ in range(n_warmup):
        with amp_ctx:
            _, loss, _ = model(x, targets=y)
        assert loss is not None
        loss.backward()
        model.zero_grad(set_to_none=True)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        with amp_ctx:
            _, loss, _ = model(x, targets=y)
        assert loss is not None
        loss.backward()
        model.zero_grad(set_to_none=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    return round((n_iters * batch_size * seq_len) / dt, 1)


@torch.no_grad()
def evaluate_lm_loss(
    model: CausalBPETransformer,
    val_tokens: np.ndarray,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    device: str,
    use_bf16: bool,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(12345)
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )
    losses: List[float] = []
    max_start = max(1, len(val_tokens) - seq_len - 2)
    for _ in range(n_batches):
        starts = rng.integers(0, max_start, size=batch_size)
        x_np = np.stack([val_tokens[s : s + seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([val_tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        with amp_ctx:
            _, loss, _ = model(x, targets=y)
        assert loss is not None
        losses.append(float(loss.item()))

    mean_loss = float(np.mean(losses))
    return {
        "val_loss_nats": round(mean_loss, 4),
        "val_ppl": round(math.exp(min(20.0, mean_loss)), 3),
    }


@torch.no_grad()
def evaluate_per_position_lm_loss(
    model: CausalBPETransformer,
    val_tokens: np.ndarray,
    seq_len: int,
    batch_size: int,
    n_seqs: int,
    device: str,
    use_bf16: bool,
    eot_token_id: int = 50256,
) -> Dict[str, Any]:
    """Evaluate pure unprobed language-modeling cross-entropy L(t) by token position t in [1, seq_len].

    Computes both:
      1. General held-out validation windows (`stream`) across `n_seqs` spans of length `seq_len`.
      2. Contiguous single-document spans (`single_doc`) of length >= `seq_len + 1` with zero `<|endoftext|>`
         resets inside the window, isolating pure intra-document long-context extrapolation.
    """
    model.eval()
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )
    n_buckets = min(64, max(8, seq_len // 64)) if seq_len >= 512 else max(4, seq_len // 16)
    bucket_w = seq_len // n_buckets

    def _eval_starts(starts_arr: np.ndarray) -> Tuple[np.ndarray, int]:
        pos_sum = np.zeros(seq_len, dtype=np.float64)
        count = 0
        eff_bs = max(1, batch_size)
        for i in range(0, len(starts_arr), eff_bs):
            b_starts = starts_arr[i : i + eff_bs]
            x_np = np.stack([val_tokens[s : s + seq_len] for s in b_starts]).astype(np.int64)
            y_np = np.stack([val_tokens[s + 1 : s + 1 + seq_len] for s in b_starts]).astype(np.int64)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            with amp_ctx:
                logits, _, _ = model(x, targets=y)
                tok_loss = (
                    F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        y.view(-1),
                        reduction="none",
                    )
                    .float()
                    .view(len(b_starts), seq_len)
                )
            pos_sum += tok_loss.cpu().numpy().sum(axis=0)
            count += len(b_starts)
        return pos_sum / max(1, count), count

    max_start = max(1, len(val_tokens) - seq_len - 2)
    stride = max(1, max_start // max(1, n_seqs))
    stream_starts = (np.arange(min(n_seqs, max_start)) * stride)[:n_seqs]
    stream_pos_loss, stream_n = _eval_starts(stream_starts)

    stream_buckets = [
        round(float(stream_pos_loss[b * bucket_w : (b + 1) * bucket_w].mean()), 4)
        for b in range(n_buckets)
    ]

    q = seq_len // 4
    out: Dict[str, Any] = {
        "seq_len": seq_len,
        "bucket_width": bucket_w,
        "n_stream_seqs": stream_n,
        "stream_buckets_nats": stream_buckets,
        "stream_quarter_means_nats": [
            round(float(stream_pos_loss[0:q].mean()), 4),
            round(float(stream_pos_loss[q : 2 * q].mean()), 4),
            round(float(stream_pos_loss[2 * q : 3 * q].mean()), 4),
            round(float(stream_pos_loss[3 * q : seq_len].mean()), 4),
        ],
    }

    # Find contiguous single-document spans (no EOT inside [s, s + seq_len))
    val_arr = np.asarray(val_tokens)
    eot_idx = np.flatnonzero(val_arr == eot_token_id)
    doc_starts: List[int] = []
    prev_end = 0
    for idx in eot_idx:
        if (int(idx) - prev_end) >= (seq_len + 1):
            doc_starts.append(prev_end)
        prev_end = int(idx) + 1
    if (len(val_arr) - prev_end) >= (seq_len + 1):
        doc_starts.append(prev_end)

    if len(doc_starts) >= 4:
        sel_docs = np.asarray(doc_starts[: min(128, len(doc_starts))], dtype=np.int64)
        doc_pos_loss, doc_n = _eval_starts(sel_docs)
        out["n_single_doc_seqs"] = doc_n
        out["single_doc_buckets_nats"] = [
            round(float(doc_pos_loss[b * bucket_w : (b + 1) * bucket_w].mean()), 4)
            for b in range(n_buckets)
        ]
        out["single_doc_quarter_means_nats"] = [
            round(float(doc_pos_loss[0:q].mean()), 4),
            round(float(doc_pos_loss[q : 2 * q].mean()), 4),
            round(float(doc_pos_loss[2 * q : 3 * q].mean()), 4),
            round(float(doc_pos_loss[3 * q : seq_len].mean()), 4),
        ]

    return out


@torch.no_grad()
def evaluate_bpe_long_context_kv(
    model: CausalBPETransformer,
    val_tokens: np.ndarray,
    cue_bundle: Dict[str, List[int]],
    seq_lengths: Sequence[int],
    batch_size: int,
    n_eval: int,
    device: str,
    use_bf16: bool,
) -> Dict[str, float]:
    """Evaluate real-prose and boilerplate multi-key KV-overwrite across context lengths."""
    model.eval()
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )
    results: Dict[str, float] = {}
    n_batches = max(1, n_eval // batch_size)

    for T_eval in seq_lengths:
        for f_mode in ("prose", "boilerplate"):
            for split in ("overwritten", "untouched"):
                rng = np.random.default_rng(9000 + T_eval + (0 if f_mode == "prose" else 37))
                correct = 0
                stale_hits = 0
                total = 0
                eff_bs = max(1, min(batch_size, (batch_size * 1024) // max(1024, T_eval)))
                eff_batches = max(1, n_eval // eff_bs)
                for _ in range(eff_batches):
                    x, y, stale = build_bpe_kv_overwrite_batch(
                        filler_tokens=val_tokens,
                        key_tokens=cue_bundle["keys"],
                        val_tokens=cue_bundle["vals"],
                        cue_prefix=cue_bundle["prefix"],
                        cue_assign=cue_bundle["assign"],
                        cue_query=cue_bundle["query"],
                        batch_size=eff_bs,
                        target_seq_len=T_eval,
                        n_keys=8,
                        n_updates=12 if T_eval <= 2048 else 20,
                        filler_mode=f_mode,
                        query_split=split,
                        rng=rng,
                        device=device,
                    )
                    with amp_ctx:
                        logits, _, _ = model(x)  # (B, 1, V)
                    preds = logits[:, -1, :].argmax(dim=-1).cpu().tolist()
                    ys = y.cpu().tolist()
                    for p, yt, st_list in zip(preds, ys, stale):
                        if p == yt:
                            correct += 1
                        elif p in st_list:
                            stale_hits += 1
                        total += 1
                tag = f"T{T_eval}_{f_mode}_{split}"
                results[f"{tag}_acc"] = round(correct / max(1, total), 4)
                if split == "overwritten":
                    results[f"{tag}_stale_err"] = round(stale_hits / max(1, total), 4)

    return results


def train_and_evaluate_bpe_arm(
    arm: str,
    cfg: ScaleLMConfig,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    cue_bundle: Dict[str, List[int]],
    boundary_token_ids: Sequence[int],
    steps: int,
    probe_steps: int,
    seq_len: int,
    micro_batch_size: int,
    grad_accum: int,
    eval_seq_lengths: Sequence[int],
    n_eval_kv: int,
    seed: int = 0,
    device: str = "cpu",
    max_arm_seconds: Optional[float] = None,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train one 12-layer BPE arm on FineWeb-Edu, run diagnostics, and run long-context probe."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(1000 + 31 * seed)
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()

    raw_model = CausalBPETransformer(cfg, arm=arm).to(device)
    n_params = raw_model.count_parameters()

    model_for_train: Any = raw_model
    if device.startswith("cuda") and hasattr(torch, "compile"):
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
        fused=device.startswith("cuda"),
    )

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )

    lr_max, lr_min = 6e-4, 6e-5
    warmup = max(10, min(200, steps // 10))
    max_start = max(1, len(train_tokens) - seq_len - 2)
    loss_log: List[float] = []
    t_start = time.time()
    completed_steps = 0

    for step in range(1, steps + 1):
        if max_arm_seconds is not None and (time.time() - t_start) > max_arm_seconds:
            print(f"[BUDGET STOP] arm={arm} reached max_arm_seconds={max_arm_seconds:.0f}s at step {step-1}", flush=True)
            break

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
            starts = rng.integers(0, max_start, size=micro_batch_size)
            x_np = np.stack([train_tokens[s : s + seq_len] for s in starts]).astype(np.int64)
            y_np = np.stack([train_tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            with amp_ctx:
                _, loss, _ = model_for_train(x, targets=y)
            assert loss is not None
            (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        completed_steps = step
        if step % max(1, steps // 10) == 0 or step == steps:
            loss_log.append(round(step_loss, 4))
            print(f"[{arm}] step {step}/{steps} loss={step_loss:.4f} ({time.time()-t_start:.1f}s)", flush=True)

    pretrain_sec = round(time.time() - t_start, 2)

    # 1. Pure pretraining LM perplexity evaluation (Gate B1)
    lm_metrics = evaluate_lm_loss(
        raw_model,
        val_tokens=val_tokens,
        seq_len=seq_len,
        batch_size=micro_batch_size,
        n_batches=max(4, min(40, len(val_tokens) // max(1, seq_len * micro_batch_size))),
        device=device,
        use_bf16=use_bf16,
    )

    # 1b. Pure unprobed per-position LM cross-entropy L(t) across t = 1..max(eval_seq_lengths) (strictly pre-probe)
    long_T = max(eval_seq_lengths)
    long_eval_bs = max(1, min(4, (micro_batch_size * seq_len) // max(1, long_T)))
    n_pos_seqs = 256 if device.startswith("cuda") else 8
    per_pos_lm = evaluate_per_position_lm_loss(
        raw_model,
        val_tokens=val_tokens,
        seq_len=long_T,
        batch_size=long_eval_bs,
        n_seqs=n_pos_seqs,
        device=device,
        use_bf16=use_bf16,
    )
    print(
        f"[{arm}] unprobed L(t) quarters (T=1..{long_T}): {per_pos_lm['stream_quarter_means_nats']}",
        flush=True,
    )

    # Optional: Save pure unprobed pretrained bf16 checkpoint strictly before KV format probe
    saved_ckpt_str: Optional[str] = None
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_obj = {
            "arm": arm,
            "seed": seed,
            "params": n_params,
            "d_ff": raw_model.d_ff,
            "completed_steps": completed_steps,
            "tokens_trained": completed_steps * micro_batch_size * grad_accum * seq_len,
            "cfg": dict(cfg.__dict__),
            "lm_metrics": lm_metrics,
            "per_position_lm_unprobed": per_pos_lm,
            "state_dict": {
                k: v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()
                for k, v in raw_model.state_dict().items()
            },
        }
        torch.save(ckpt_obj, checkpoint_path)
        saved_ckpt_str = str(checkpoint_path)
        print(f"[{arm}] saved pure unprobed bf16 checkpoint -> {saved_ckpt_str}", flush=True)

    # 2. 12-Layer clock hierarchy & boundary lift diagnostic (Gate B3)
    sample_bs = min(8, micro_batch_size)
    s_starts = np.arange(sample_bs) * min(seq_len, max(1, (len(val_tokens) - seq_len - 1) // max(1, sample_bs)))
    sample_np = np.stack([val_tokens[s : s + seq_len] for s in s_starts]).astype(np.int64)
    sample_x = torch.from_numpy(sample_np).to(device)
    b_set = set(int(t) for t in boundary_token_ids)
    # Token following punctuation / newline is a clause/sentence/line boundary start
    prev_is_punct = np.isin(sample_np[:, :-1], list(b_set))
    b_mask_np = np.concatenate([np.ones((sample_bs, 1), dtype=np.float32), prev_is_punct.astype(np.float32)], axis=1)
    clock_diag = summarize_deep_clock_hierarchy(
        raw_model,
        sample_tokens=sample_x,
        boundary_mask=torch.from_numpy(b_mask_np).to(device),
    )

    # 3. Throughput benchmark (Gate B4: compiled training speed at T=seq_len + eager/Triton long-context T=4096)
    tps_train_compiled = benchmark_throughput_tok_per_sec(
        model_for_train, seq_len=seq_len, batch_size=micro_batch_size, device=device, use_bf16=use_bf16
    )
    tps_train_eager = benchmark_throughput_tok_per_sec(
        raw_model, seq_len=seq_len, batch_size=max(2, micro_batch_size // 2), device=device, use_bf16=use_bf16
    )
    long_T = max(eval_seq_lengths)
    long_bs = max(1, (micro_batch_size * seq_len) // long_T)
    tps_long_compiled = benchmark_throughput_tok_per_sec(
        model_for_train,
        seq_len=long_T,
        batch_size=long_bs,
        device=device,
        use_bf16=use_bf16,
    )
    tps_long_eager = benchmark_throughput_tok_per_sec(
        raw_model,
        seq_len=long_T,
        batch_size=max(1, long_bs // 2),
        device=device,
        use_bf16=use_bf16,
    )

    # 4. Identical short mixed probe so every arm learns the natural-prose KV prompt format (Gate B2)
    short_probe_cutoff = int(0.375 * probe_steps)
    for p_step in range(1, probe_steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = 2e-4
        opt.zero_grad(set_to_none=True)

        # 50% pure LM batch + 50% real-prose KV-overwrite batch at T <= seq_len (all T > seq_len remain strictly OOD)
        starts = rng.integers(0, max_start, size=max(1, micro_batch_size // 2))
        x_lm = torch.from_numpy(np.stack([train_tokens[s : s + seq_len] for s in starts]).astype(np.int64)).to(device)
        y_lm = torch.from_numpy(np.stack([train_tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)).to(
            device
        )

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
            _, loss_lm, _ = raw_model(x_lm, targets=y_lm)
            logits_kv, _, _ = raw_model(x_kv)
            loss_kv = F.cross_entropy(logits_kv[:, -1, :], y_kv)
            assert loss_lm is not None
            total_probe_loss = 0.5 * loss_lm + 0.5 * loss_kv
        total_probe_loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        if p_step % max(1, probe_steps // 4) == 0 or p_step == probe_steps:
            print(
                f"[{arm}] probe {p_step}/{probe_steps} (T={p_seq_len}) "
                f"loss_kv={float(loss_kv.item()):.4f} loss_lm={float(loss_lm.item()):.4f}",
                flush=True,
            )

    kv_metrics = evaluate_bpe_long_context_kv(
        raw_model,
        val_tokens=val_tokens,
        cue_bundle=cue_bundle,
        seq_lengths=eval_seq_lengths,
        batch_size=max(2, micro_batch_size // 2),
        n_eval=n_eval_kv,
        device=device,
        use_bf16=use_bf16,
    )

    total_wall = round(time.time() - t_start, 2)
    est_cost_usd = round(total_wall * H100_RATE_PER_SEC, 3) if device.startswith("cuda") else 0.0
    return {
        "arm": arm,
        "seed": seed,
        "params": n_params,
        "d_ff": raw_model.d_ff,
        "completed_steps": completed_steps,
        "tokens_trained": completed_steps * micro_batch_size * grad_accum * seq_len,
        "pretrain_sec": pretrain_sec,
        "total_wall_sec": total_wall,
        "estimated_h100_usd": est_cost_usd,
        "loss_curve": loss_log,
        "lm_metrics": lm_metrics,
        "per_position_lm_unprobed": per_pos_lm,
        "checkpoint_path": saved_ckpt_str,
        "throughput": {
            f"tok_per_sec_T{seq_len}": tps_train_compiled,
            f"tok_per_sec_T{long_T}": tps_long_compiled,
            f"eager_tok_per_sec_T{seq_len}": tps_train_eager,
            f"eager_tok_per_sec_T{long_T}": tps_long_eager,
        },
        "kv_long_context": kv_metrics,
        "clock_hierarchy": clock_diag,
    }


def format_bpe_markdown_report(payload: Dict[str, Any]) -> str:
    runs = payload["runs"]
    lines: List[str] = []
    lines.append(f"# State-Gated RoPE — 12-Layer BPE Results (`mode={payload['mode']}`)\n")
    lines.append(
        f"- Total GPU/wall time: `{payload['total_wall_sec']:.1f}s` "
        f"(estimated Modal H100 spend: **`${payload['estimated_total_usd']:.2f}`** / `$30.00` free credit)\n"
    )

    lines.append("## 1. Language Modeling Perplexity & Throughput\n")
    t_keys = list(runs[0]["throughput"].keys())
    t_hdr = " | ".join(t_keys)
    t_align = "|".join(["---:"] * len(t_keys))
    lines.append(f"| Arm | Seed | Params | d_ff | Val Loss (nats) | Val PPL | {t_hdr} |")
    lines.append(f"|---|---:|---:|---:|---:|---:|{t_align}|")
    for r in runs:
        t_vals = " | ".join(f"{r['throughput'][k]:,.0f}" for k in t_keys)
        lines.append(
            f"| `{r['arm']}` | {r.get('seed', 0)} | {r['params']:,d} | {r['d_ff']} | "
            f"{r['lm_metrics']['val_loss_nats']:.4f} | {r['lm_metrics']['val_ppl']:.2f} | "
            f"{t_vals} |"
        )
    lines.append("")

    if any("per_position_lm_unprobed" in r for r in runs):
        lines.append("## 1b. Unprobed Natural Per-Position LM Loss `L(t)` (Pre-Probe)\n")
        lines.append("| Arm (Seed) | Stream Q1 (`1..1k`) | Stream Q2 (`1k..2k`) | Stream Q3 (`2k..3k`) | Stream Q4 (`3k..4k`) | Single-Doc Q1..Q4 |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for r in runs:
            pp = r.get("per_position_lm_unprobed")
            if not pp:
                continue
            sq = pp["stream_quarter_means_nats"]
            dq = pp.get("single_doc_quarter_means_nats")
            dq_str = " / ".join(f"{v:.4f}" for v in dq) if dq else "n/a"
            lines.append(
                f"| `{r['arm']}` (s{r.get('seed', 0)}) | {sq[0]:.4f} | {sq[1]:.4f} | {sq[2]:.4f} | {sq[3]:.4f} | `{dq_str}` |"
            )
        lines.append("")

    lines.append("## 2. Real-Prose Long-Context KV-Overwrite Accuracy\n")
    kv_keys = [k for k in runs[0]["kv_long_context"].keys() if k.endswith("_acc")]
    lines.append("| Arm (Seed) | " + " | ".join(kv_keys) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(kv_keys)) + "|")
    for r in runs:
        vals = " | ".join(f"{r['kv_long_context'][k]:.3f}" for k in kv_keys)
        lines.append(f"| `{r['arm']}` (s{r.get('seed', 0)}) | {vals} |")
    lines.append("")

    stale_keys = [k for k in runs[0]["kv_long_context"].keys() if k.endswith("_stale_err")]
    if stale_keys:
        lines.append("### Overwritten-Key Stale-Memory Error Rate (Lower is Better)\n")
        lines.append("| Arm (Seed) | " + " | ".join(stale_keys) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(stale_keys)) + "|")
        for r in runs:
            vals = " | ".join(f"{r['kv_long_context'][k]:.3f}" for k in stale_keys)
            lines.append(f"| `{r['arm']}` (s{r.get('seed', 0)}) | {vals} |")
        lines.append("")

    lines.append("## 3. 12-Layer Clock Odometer Diagnostics\n")
    for r in runs:
        ch = r["clock_hierarchy"]
        if not ch.get("has_learned_gate"):
            continue
        lines.append(
            f"### `{r['arm']}` (seed={r.get('seed', 0)}) — Non-degenerate layers: `{ch['non_degenerate_layers']}/{ch['n_layers']}` "
            f"(`Gate B3 = {'PASS' if ch['gate_b3_pass'] else 'FAIL'}`)\n"
        )
        lines.append("| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |")
        lines.append("|---:|---:|---:|---:|---|")
        for l_info in ch["layers"]:
            br = l_info.get("boundary_ratio", 1.0)
            lines.append(
                f"| L{l_info['layer']} | {l_info['mean_g']:.3f} | {l_info['within_seq_std_g']:.3f} | "
                f"{br:.3f}× | `{l_info['status']}` |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Modal 1.0+ Cloud Definition (Lazy-loaded so `--local-smoke` needs no Modal)
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False

if HAS_MODAL:
    app = modal.App("state-gated-rope-124m-fineweb")
    data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "datasets", "numpy", "huggingface_hub")
        .add_local_python_source("bpe_124m")
    )

    @app.function(image=image, cpu=8.0, memory=16384, volumes={"/cache": data_vol}, timeout=3600)
    def prepare_fineweb_bpe_shards(train_target_tokens: int = 220_000_000, val_target_tokens: int = 4_000_000) -> Dict[str, Any]:
        """Stream and tokenize FineWeb-Edu on cheap CPU once; cache uint16 shards to Modal Volume."""
        import tiktoken
        from datasets import load_dataset

        cache_dir = Path("/cache/fineweb_edu_gpt2")
        cache_dir.mkdir(parents=True, exist_ok=True)
        train_path = cache_dir / f"train_{train_target_tokens // 1_000_000}M.bin"
        val_path = cache_dir / f"val_{val_target_tokens // 1_000_000}M.bin"
        meta_path = cache_dir / "cues_meta.json"

        enc = tiktoken.get_encoding("gpt2")

        # Build single-token keys & values for unambiguous 1-token BPE KV-overwrite accuracy
        candidate_keys = [
            " alpha", " beta", " gamma", " delta", " sigma", " omega",
            " north", " south", " east", " west", " central", " prime",
            " core", " node", " port", " link", " gate", " wave",
            " beam", " host", " root", " peak", " base", " axis",
            " mode", " field", " zone", " track", " frame", " pulse",
        ]
        candidate_vals = [
            " Paris", " London", " Rome", " Tokyo", " Boston", " Chicago",
            " Texas", " Berlin", " Madrid", " Dublin", " Oxford", " York",
            " Milan", " Miami", " Denver", " Austin", " Seattle", " Dallas",
            " India", " China", " Japan", " France", " Spain", " Egypt",
            " Canada", " Brazil", " Mexico", " Sweden", " Norway", " Poland",
        ]
        used_ids = set()
        single_keys: List[int] = []
        for w in candidate_keys:
            ids = enc.encode_ordinary(w)
            if len(ids) == 1 and ids[0] not in used_ids:
                single_keys.append(ids[0])
                used_ids.add(ids[0])
        single_vals: List[int] = []
        for w in candidate_vals:
            ids = enc.encode_ordinary(w)
            if len(ids) == 1 and ids[0] not in used_ids:
                single_vals.append(ids[0])
                used_ids.add(ids[0])
        # Deterministic fallback if tokenizer vocabulary ever yields <12 items
        if len(single_keys) < 12 or len(single_vals) < 12:
            for tid in range(1000, 20000):
                if tid in used_ids:
                    continue
                s = enc.decode([tid])
                if s.startswith(" ") and s[1:].isalpha() and len(s) >= 5:
                    if len(single_keys) < 12 and s[1:].islower():
                        single_keys.append(tid)
                        used_ids.add(tid)
                    elif len(single_vals) < 12 and s[1].isupper() and s[2:].islower():
                        single_vals.append(tid)
                        used_ids.add(tid)
                if len(single_keys) >= 12 and len(single_vals) >= 12:
                    break
        assert len(single_keys) >= 12 and len(single_vals) >= 12

        cues = {
            "keys": single_keys[:12],
            "vals": single_vals[:12],
            "prefix": enc.encode_ordinary("\nState "),
            "assign": enc.encode_ordinary(" is currently"),
            "query": enc.encode_ordinary("\nQuery: State "),
            "boundary_tokens": [
                enc.encode_ordinary(".")[0],
                enc.encode_ordinary(",")[0],
                enc.encode_ordinary(";")[0],
                enc.encode_ordinary(":")[0],
                enc.encode_ordinary("\n")[0],
            ],
        }
        meta_path.write_text(json.dumps(cues))

        if train_path.exists() and val_path.exists():
            return {"train_path": str(train_path), "val_path": str(val_path), "meta_path": str(meta_path), "cached": True}

        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        eot = enc.eot_token

        def fill_shard(out_file: Path, n_target: int, doc_iter) -> int:
            written = 0
            next_report = 50_000_000
            buf: List[int] = []
            text_batch: List[str] = []
            t_shard = time.time()
            with open(out_file, "wb") as f:
                for row in doc_iter:
                    text_batch.append(row["text"])
                    if len(text_batch) >= 256:
                        encoded_batch = enc.encode_ordinary_batch(text_batch, num_threads=8)
                        text_batch.clear()
                        for toks in encoded_batch:
                            toks.append(eot)
                            buf.extend(toks)
                        if len(buf) >= 2_000_000:
                            take = min(len(buf), n_target - written)
                            arr = np.asarray(buf[:take], dtype=np.uint16)
                            f.write(arr.tobytes())
                            written += len(arr)
                            buf.clear()
                            if written >= next_report:
                                print(
                                    f"      [shard {out_file.name}] {written/1e6:.1f}M / {n_target/1e6:.1f}M tokens "
                                    f"({time.time()-t_shard:.1f}s)",
                                    flush=True,
                                )
                                next_report += 50_000_000
                            if written >= n_target:
                                break
                if text_batch and written < n_target:
                    for toks in enc.encode_ordinary_batch(text_batch, num_threads=8):
                        toks.append(eot)
                        buf.extend(toks)
                    text_batch.clear()
                if buf and written < n_target:
                    arr = np.asarray(buf[: n_target - written], dtype=np.uint16)
                    f.write(arr.tobytes())
                    written += len(arr)
            return written

        it = iter(ds)
        val_written = fill_shard(val_path, val_target_tokens, it)
        train_written = fill_shard(train_path, train_target_tokens, it)
        data_vol.commit()
        return {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "meta_path": str(meta_path),
            "val_tokens": val_written,
            "train_tokens": train_written,
            "cached": False,
        }

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=21600)
    def run_h100_arm(
        arm: str,
        shard_info: Dict[str, Any],
        steps: int,
        probe_steps: int,
        max_arm_seconds: float,
        seed: int = 0,
        save_checkpoint: bool = False,
    ) -> Dict[str, Any]:
        data_vol.reload()
        train_mm = np.memmap(shard_info["train_path"], dtype=np.uint16, mode="r")
        val_mm = np.memmap(shard_info["val_path"], dtype=np.uint16, mode="r")
        cues = json.loads(Path(shard_info["meta_path"]).read_text())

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
        ckpt_path = (
            Path(f"/cache/checkpoints/{arm}_124m_{steps}steps_s{seed}.pt")
            if save_checkpoint
            else None
        )
        res = train_and_evaluate_bpe_arm(
            arm=arm,
            cfg=cfg,
            train_tokens=train_mm,
            val_tokens=val_mm,
            cue_bundle=cues,
            boundary_token_ids=cues["boundary_tokens"],
            steps=steps,
            probe_steps=probe_steps,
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
        if save_checkpoint:
            data_vol.commit()
        return res

    @app.local_entrypoint()
    def modal_main(
        mode: str = "pilot",
        arms: str = "standard_rope,unary_gated_qk,flash_scalar_forget,v2_spiral_qkv",
        max_dollars: float = 24.0,
        seed: int = 0,
        seeds: str = "",
        job_specs: str = "",
        out_tag: str = "",
        parallel: bool = True,
        steps_override: int = 0,
        probe_steps_override: int = 0,
        save_checkpoint: bool = False,
    ) -> None:
        arm_list = [a.strip() for a in arms.split(",") if a.strip()]
        seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()] if seeds.strip() else [seed]
        if mode == "smoke":
            steps, probe_steps = 60, 16
            train_toks, val_toks = 6_000_000, 1_000_000
        elif mode == "pilot":
            steps, probe_steps = 400, 80
            train_toks, val_toks = 35_000_000, 2_000_000
        elif mode == "confirmatory":
            steps, probe_steps = 3200, 320
            train_toks, val_toks = 220_000_000, 4_000_000
        elif mode == "confirmatory_500m":
            steps, probe_steps = 7630, 400
            train_toks, val_toks = 505_000_000, 5_000_000
        else:
            raise ValueError(f"mode must be 'smoke', 'pilot', 'confirmatory', or 'confirmatory_500m', got {mode!r}")

        if steps_override > 0:
            steps = steps_override
            train_toks = max(train_toks, steps * 65536 + 15_000_000)
        if probe_steps_override > 0:
            probe_steps = probe_steps_override

        if job_specs.strip():
            jobs = []
            for spec in job_specs.split(","):
                spec = spec.strip()
                if not spec:
                    continue
                a_name, s_str = spec.split(":")
                jobs.append((a_name.strip(), int(s_str.strip())))
            arm_list = list(dict.fromkeys(a for a, _ in jobs))
            seed_list = list(dict.fromkeys(s for _, s in jobs))
        else:
            jobs = [(arm, sd) for sd in seed_list for arm in arm_list]
        max_total_gpu_sec = max_dollars / H100_RATE_PER_SEC
        per_arm_cap_sec = max_total_gpu_sec / max(1, len(jobs))

        print(f"[1/2] Preparing FineWeb-Edu BPE shards on CPU Volume (mode={mode})...", flush=True)
        shard_info = prepare_fineweb_bpe_shards.remote(train_toks, val_toks)
        print(f"      Shard status: {shard_info}", flush=True)

        tag = out_tag.strip() if out_tag.strip() else mode
        out_dir = Path("results")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / f"fineweb_124m_{tag}.json"
        out_md = out_dir / f"fineweb_124m_{tag}.md"

        runs: List[Dict[str, Any]] = []
        spent_usd = 0.0
        t0 = time.time()

        print(
            f"[2/2] Running {len(jobs)} 124M jobs ({len(arm_list)} arms x {len(seed_list)} seeds) on H100 "
            f"(parallel={parallel}, hard cap=${max_dollars:.2f}, per-job cap={per_arm_cap_sec/60:.1f} min)...",
            flush=True,
        )
        if parallel and len(jobs) > 1:
            call_args = [
                (arm, shard_info, steps, probe_steps, per_arm_cap_sec, sd, save_checkpoint)
                for (arm, sd) in jobs
            ]
            for res in run_h100_arm.starmap(call_args):
                runs.append(res)
                spent_usd += res["estimated_h100_usd"]
            final_payload = {
                "mode": mode,
                "tag": tag,
                "arms": arm_list,
                "seeds": seed_list,
                "total_wall_sec": round(time.time() - t0, 2),
                "estimated_total_usd": round(spent_usd, 3),
                "runs": runs,
            }
            out_json.write_text(json.dumps(final_payload, indent=2))
            out_md.write_text(format_bpe_markdown_report(final_payload))
        else:
            for arm, sd in jobs:
                remaining_usd = max_dollars - spent_usd
                if remaining_usd <= 0.50:
                    print(f"[BUDGET GUARD] Stopping before {arm} (seed={sd}); remaining budget ${remaining_usd:.2f}", flush=True)
                    break
                rem_sec = min(per_arm_cap_sec, remaining_usd / H100_RATE_PER_SEC)
                res = run_h100_arm.remote(
                    arm=arm,
                    shard_info=shard_info,
                    steps=steps,
                    probe_steps=probe_steps,
                    max_arm_seconds=rem_sec,
                    seed=sd,
                    save_checkpoint=save_checkpoint,
                )
                runs.append(res)
                spent_usd += res["estimated_h100_usd"]

                partial_payload = {
                    "mode": mode,
                    "tag": tag,
                    "arms": arm_list,
                    "seeds": seed_list,
                    "total_wall_sec": round(time.time() - t0, 2),
                    "estimated_total_usd": round(spent_usd, 3),
                    "runs": runs,
                }
                out_json.write_text(json.dumps(partial_payload, indent=2))
                out_md.write_text(format_bpe_markdown_report(partial_payload))
                print(f"      Saved checkpoint -> {out_json} (spent ~${spent_usd:.2f})", flush=True)

        print(f"\nCompleted {len(runs)} arms (~${spent_usd:.2f}). Summary written to {out_md}", flush=True)


def run_local_smoke() -> None:
    """Fast local end-to-end verification of the 12-layer BPE training & evaluation pipeline."""
    rng = np.random.default_rng(42)
    vocab_size = 512
    train_toks = rng.integers(0, 400, size=40_000, dtype=np.uint16)
    val_toks = rng.integers(0, 400, size=10_000, dtype=np.uint16)
    cues = {
        "keys": list(range(400, 412)),
        "vals": list(range(412, 424)),
        "prefix": [425, 426],
        "assign": [427],
        "query": [428, 426],
        "boundary_tokens": [10, 20, 30],
    }
    cfg = ScaleLMConfig(
        vocab_size=vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=4,
        base_d_ff=128,
        rope_base=1000.0,
        d_gate_ema=16,
        d_gate_gram=6,
        param_match=True,
    )
    runs = []
    t0 = time.time()
    for arm in ("standard_rope", "v2_spiral_qkv", "v2_spiral_62_2", "v2_spiral_flex"):
        runs.append(
            train_and_evaluate_bpe_arm(
                arm=arm,
                cfg=cfg,
                train_tokens=train_toks,
                val_tokens=val_toks,
                cue_bundle=cues,
                boundary_token_ids=cues["boundary_tokens"],
                steps=6,
                probe_steps=4,
                seq_len=128,
                micro_batch_size=4,
                grad_accum=1,
                eval_seq_lengths=(128, 256),
                n_eval_kv=16,
                seed=0,
                device="cpu",
            )
        )
    payload = {
        "mode": "local_smoke",
        "total_wall_sec": round(time.time() - t0, 2),
        "estimated_total_usd": 0.0,
        "runs": runs,
    }
    print(format_bpe_markdown_report(payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-smoke", action="store_true", help="Run local CPU verification smoke test")
    args = parser.parse_args()
    if args.local_smoke:
        run_local_smoke()
    else:
        print("Use `python3 modal_fineweb_124m.py --local-smoke` locally, or `modal run modal_fineweb_124m.py --mode pilot` on Modal.")
