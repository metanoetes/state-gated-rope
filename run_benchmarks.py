"""Benchmark harness for State-Gated RoPE pre-registered experiments.

Supports multiprocessing across seeds/arms on Apple Silicon CPU/MPS and saves
full per-seed metrics, clock diagnostics, and summary tables to `results/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from state_gated_rope import (
    CONTENT_VOCAB,
    TOTAL_VOCAB,
    CausalAttentionArm,
    ToyCausalTransformer,
    generate_kv_overwrite_batch,
    generate_mqar_batch,
    generate_semantic_offset_batch,
)

ALL_ARMS = list(CausalAttentionArm.VALID_ARMS)


def set_seed(seed: int) -> np.random.Generator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


@torch.no_grad()
def evaluate_mqar(model: ToyCausalTransformer, device: str, n_eval: int = 1024) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128

    specs = [
        ("rep_L16", "rep", 16),
        ("rep_L48", "rep", 48),
        ("rep_L128", "rep", 128),
        ("rep_L256", "rep", 256),
        ("rep_L384", "rep", 384),
        ("motif2_L48", "rep_motif2", 48),
        ("motif2_L128", "rep_motif2", 128),
        ("motif2_L256", "rep_motif2", 256),
        ("nonrep_L16", "nonrep", 16),
        ("nonrep_L48", "nonrep", 48),
        ("nonrep_L128", "nonrep", 128),
        ("nonrep_L256", "nonrep", 256),
    ]
    for name, mode, flen in specs:
        correct = 0
        total = 0
        for _ in range(n_eval // bs):
            x, y, _ = generate_mqar_batch(bs, filler_len=flen, mode=mode, rng=eval_rng, n_queries=1, device=device)
            logits, _ = model(x)
            preds = logits.argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += bs
        results[name] = round(correct / total, 4)

    # Record clock compression diagnostic on rep_L256 vs nonrep_L256
    diag_rng = np.random.default_rng(7777)
    x_rep, _, _ = generate_mqar_batch(16, filler_len=256, mode="rep", rng=diag_rng, n_queries=1, device=device)
    x_non, _, _ = generate_mqar_batch(16, filler_len=256, mode="nonrep", rng=diag_rng, n_queries=1, device=device)
    _, d_rep = model(x_rep, return_diagnostics=True)
    _, d_non = model(x_non, return_diagnostics=True)
    if d_rep and "clock" in d_rep[0]:
        results["layer0_total_phase_ticks_rep256"] = round(float(d_rep[0]["clock"][:, :, -1].mean().item()), 2)
        results["layer0_total_phase_ticks_nonrep256"] = round(float(d_non[0]["clock"][:, :, -1].mean().item()), 2)
    elif d_rep and "cum_log_decay" in d_rep[0]:
        results["layer0_total_log_decay_rep256"] = round(float(d_rep[0]["cum_log_decay"][:, :, -1].mean().item()), 2)
        results["layer0_total_log_decay_nonrep256"] = round(float(d_non[0]["cum_log_decay"][:, :, -1].mean().item()), 2)

    return results


@torch.no_grad()
def evaluate_kv_overwrite(model: ToyCausalTransformer, device: str, n_eval: int = 1024) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128

    # Condition tuples: (label, n_updates, filler_len, mode)
    conds = [
        ("id_rep", 8, 32, "rep"),
        ("id_nonrep", 8, 32, "nonrep"),
        ("ood_rep_L256", 8, 256, "rep"),
        ("ood_updates24_nonrep", 24, 64, "nonrep"),
        ("ood_updates24_rep", 24, 128, "rep"),
    ]
    for label, n_upd, flen, mode in conds:
        for split in ("overwritten", "untouched"):
            correct = 0
            stale_hits = 0
            total = 0
            for _ in range(n_eval // bs):
                ob = generate_kv_overwrite_batch(
                    bs,
                    n_updates=n_upd,
                    filler_len=flen,
                    mode=mode,
                    rng=eval_rng,
                    query_split=split,
                    n_queries=1,
                    device=device,
                )
                logits, _ = model(ob.x)
                preds = logits.argmax(dim=-1).cpu().tolist()
                ys = ob.y.cpu().tolist()
                for b_i, (p, y_true) in enumerate(zip(preds, ys)):
                    if p == y_true:
                        correct += 1
                    elif p in ob.stale_vals[b_i]:
                        stale_hits += 1
                    total += 1
            results[f"{label}_{split}_acc"] = round(correct / total, 4)
            if split == "overwritten":
                results[f"{label}_stale_err"] = round(stale_hits / total, 4)

    return results


@torch.no_grad()
def evaluate_semantic_offset(model: ToyCausalTransformer, device: str, n_eval: int = 1024) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128

    # 1. Fixed dwell = 1 sanity control (token offset == semantic offset)
    for k_list, tag in [((1, 2, 4, 6, 8), "fixed1_all"), ((4, 6, 8), "fixed1_interior")]:
        correct = 0
        total = 0
        for _ in range(n_eval // bs):
            x, y, _ = generate_semantic_offset_batch(
                bs, max_dwell=1, rng=eval_rng, allowed_offsets=k_list, fixed_dwell=True, device=device
            )
            preds = model(x)[0].argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += bs
        results[tag] = round(correct / total, 4)

    # 2. ID variable dwell [1..5] broken down by near (k=1,2), interior bandpass (k=4,6,8), and per-k
    for k_list, tag in [
        ((1, 2, 4, 6, 8), "id_dwell5_all"),
        ((1, 2), "id_dwell5_near_k12"),
        ((4, 6, 8), "id_dwell5_interior_k468"),
    ]:
        correct = 0
        total = 0
        for _ in range(n_eval // bs):
            x, y, _ = generate_semantic_offset_batch(
                bs, max_dwell=5, rng=eval_rng, allowed_offsets=k_list, fixed_dwell=False, device=device
            )
            preds = model(x)[0].argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += bs
        results[tag] = round(correct / total, 4)

    # 3. OOD long stutter dwell [1..12]
    for k_list, tag in [
        ((1, 2, 4, 6, 8), "ood_dwell12_all"),
        ((4, 6, 8), "ood_dwell12_interior_k468"),
    ]:
        correct = 0
        total = 0
        for _ in range(n_eval // bs):
            x, y, _ = generate_semantic_offset_batch(
                bs, max_dwell=12, rng=eval_rng, allowed_offsets=k_list, fixed_dwell=False, device=device
            )
            preds = model(x)[0].argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += bs
        results[tag] = round(correct / total, 4)

    return results


def train_and_eval_job(job: Tuple[str, str, int, int, int, str, int]) -> Dict[str, Any]:
    """Worker entrypoint for a single (task, arm, seed) run."""
    task, arm, seed, steps, batch_size, device, n_eval = job

    t0 = time.time()
    rng = set_seed(1000 * (1 + ["mqar", "kv_overwrite", "semantic_offset"].index(task)) + 17 * seed)

    model = ToyCausalTransformer(
        vocab_size=TOTAL_VOCAB,
        n_classes=CONTENT_VOCAB,
        arm=arm,
        d_model=64,
        n_heads=4,
        n_layers=2,
        param_match=True,
        rope_base=500.0,
    ).to(device)

    lr_max = 3.5e-3
    lr_min = 3.5e-4
    warmup = max(40, steps // 20)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-2)

    loss_curve: List[float] = []
    running_loss = 0.0
    s1 = int(0.22 * steps)
    s2 = int(0.42 * steps)

    for step in range(1, steps + 1):
        model.train()
        if step <= warmup:
            lr = lr_max * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        if task == "mqar":
            # Staged filler curriculum (identical across all arms) so 2-layer induction head forms cleanly
            if step <= s1:
                flen, npairs = 0, 6
            elif step <= s2:
                flen, npairs = int(rng.choice([8, 16])), 8
            else:
                flen, npairs = int(rng.choice([16, 24, 32, 48])), 8
            mode = "rep" if (step % 2 == 0) else "nonrep"
            x, y_mat, q_pos = generate_mqar_batch(
                batch_size, filler_len=flen, mode=mode, rng=rng, n_pairs=npairs, n_queries=4, device=device
            )
            logits, _ = model(x, query_positions=q_pos)
            loss = F.cross_entropy(logits.reshape(-1, CONTENT_VOCAB), y_mat.reshape(-1))

        elif task == "kv_overwrite":
            if step <= s1:
                n_upd, flen, nkeys = 0, 0, 6
            elif step <= s2:
                n_upd, flen, nkeys = 4, int(rng.choice([0, 8, 16])), 8
            else:
                n_upd, flen, nkeys = int(rng.choice([6, 8, 10])), int(rng.choice([16, 32, 48])), 8
            mode = "rep" if (step % 2 == 0) else "nonrep"
            ob = generate_kv_overwrite_batch(
                batch_size,
                n_updates=n_upd,
                filler_len=flen,
                mode=mode,
                rng=rng,
                n_keys=nkeys,
                n_queries=4,
                device=device,
            )
            logits, _ = model(ob.x, query_positions=ob.q_positions)
            loss = F.cross_entropy(logits.reshape(-1, CONTENT_VOCAB), ob.y.reshape(-1))

        elif task == "semantic_offset":
            max_dw = 1 if (step <= int(0.15 * steps) or step % 5 == 0) else 5
            fixed = max_dw == 1
            x, y, _ = generate_semantic_offset_batch(
                batch_size, max_dwell=max_dw, rng=rng, allowed_offsets=(1, 2, 4, 6, 8), fixed_dwell=fixed, device=device
            )
            logits, _ = model(x)
            loss = F.cross_entropy(logits, y)
        else:
            raise ValueError(f"Unknown task {task}")

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running_loss += float(loss.item())
        if step % max(1, steps // 10) == 0:
            loss_curve.append(round(running_loss / max(1, steps // 10), 4))
            running_loss = 0.0

    if task == "mqar":
        metrics = evaluate_mqar(model, device=device, n_eval=n_eval)
    elif task == "kv_overwrite":
        metrics = evaluate_kv_overwrite(model, device=device, n_eval=n_eval)
    elif task == "semantic_offset":
        metrics = evaluate_semantic_offset(model, device=device, n_eval=n_eval)

    # Extract learned gate hyper-parameters if present
    gate_stats: Dict[str, Any] = {}
    for li, blk in enumerate(model.blocks):
        attn = blk.attn
        if hasattr(attn, "ema_gate"):
            gammas = attn.ema_gate.get_gammas().detach().cpu().tolist()
            kappas = F.softplus(attn.ema_gate.alpha).detach().cpu().tolist()
            gate_stats[f"L{li}_gammas"] = [round(v, 3) for v in gammas]
            gate_stats[f"L{li}_kappas"] = [round(v, 3) for v in kappas]
        if hasattr(attn, "gram_gate"):
            gammas = attn.gram_gate.get_gammas().detach().cpu().tolist()
            taus = attn.gram_gate.get_taus().detach().cpu().tolist()
            kappas = F.softplus(attn.gram_gate.alpha).detach().cpu().tolist()
            gate_stats[f"L{li}_gammas"] = [round(v, 3) for v in gammas]
            gate_stats[f"L{li}_taus"] = [round(v, 3) for v in taus]
            gate_stats[f"L{li}_kappas"] = [round(v, 3) for v in kappas]
        if hasattr(attn, "forget_eta"):
            lams = F.softplus(attn.forget_eta).detach().cpu().tolist()
            gate_stats[f"L{li}_lambdas"] = [round(v, 3) for v in lams]
        if hasattr(attn, "spiral_eta"):
            lams = F.softplus(attn.spiral_eta).detach().cpu().tolist()
            gate_stats[f"L{li}_spiral_lambdas"] = [round(v, 4) for v in lams]

    elapsed = round(time.time() - t0, 2)
    print(
        f"[DONE] task={task:15s} arm={arm:18s} seed={seed} ({elapsed:5.1f}s) "
        f"loss_end={loss_curve[-1]:.4f} metrics={json.dumps(metrics)}",
        flush=True,
    )
    return {
        "task": task,
        "arm": arm,
        "seed": seed,
        "params": model.count_parameters(),
        "steps": steps,
        "batch_size": batch_size,
        "elapsed_sec": elapsed,
        "loss_curve": loss_curve,
        "metrics": metrics,
        "gate_stats": gate_stats,
    }


def aggregate_results(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for r in runs:
        grouped.setdefault(r["task"], {}).setdefault(r["arm"], []).append(r)

    summary: Dict[str, Any] = {}
    for task, by_arm in grouped.items():
        summary[task] = {}
        for arm, arm_runs in by_arm.items():
            metric_keys = list(arm_runs[0]["metrics"].keys())
            agg_m: Dict[str, Any] = {"n_seeds": len(arm_runs), "params": arm_runs[0]["params"]}
            for k in metric_keys:
                vals = [ar["metrics"][k] for ar in arm_runs]
                agg_m[k] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 4),
                    "per_seed": vals,
                }
            summary[task][arm] = agg_m
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["mqar", "kv_overwrite", "semantic_offset"])
    parser.add_argument("--arms", nargs="+", default=ALL_ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-eval", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=str, default="results/full_benchmark.json")
    args = parser.parse_args()

    jobs = [
        (task, arm, seed, args.steps, args.batch_size, args.device, args.n_eval)
        for task in args.tasks
        for arm in args.arms
        for seed in args.seeds
    ]

    print(
        f"Launching {len(jobs)} runs across tasks={args.tasks}, arms={len(args.arms)}, "
        f"seeds={args.seeds}, steps={args.steps}, workers={args.workers}, device={args.device}",
        flush=True,
    )
    t_start = time.time()
    runs: List[Dict[str, Any]] = []

    if args.workers <= 1:
        for j in jobs:
            runs.append(train_and_eval_job(j))
    else:
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for res in ex.map(train_and_eval_job, jobs):
                runs.append(res)

    total_sec = round(time.time() - t_start, 2)
    payload = {
        "config": vars(args),
        "total_wall_sec": total_sec,
        "summary": aggregate_results(runs),
        "runs": runs,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {len(runs)} runs in {total_sec:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
