"""Reviewer-2 v0.4 Closure Suite on Modal H100 (~$6.20, 3x H100 Parallel + 1x Short Inference Audit).

Closes every empirical Reviewer-2 critique on `state-gated-rope` v0.3.0 without touching any frozen
confirmatory artifacts (`PREREG*.md`, `SCALING_PLAN_350M_1P3B.md`, or existing `results/*`):

1. **Missing Modern Hybrid Baseline (`irope_3to1`, `seed=0`, 500M tokens, `123,587,328` matched params):**
   Trains a strictly parameter-matched `3:1` global-RoPE:NoPE layer-interleaved baseline (`L3, L7, L11` NoPE;
   SmolLM3-style global RoPE without local sliding window) on the exact same `500M`-token `FineWeb-Edu` shard and audits it identically
   to all 11 prior checkpoints (raw streaming, Llama-4 causal `nope_mscale`, and oracle `static YaRN + nope_mscale`).
2. **3-Seed Replication of `split_ema2_rolesplit_60_4` (`seeds 1, 2` alongside existing `seed=0`):**
   Eliminates `n = 1` selection-bias risk across 11 single-seed arms by computing 3-seed `mean ± std`
   and paired Student-$t$ statistics against `standard_rope` (`s0, s1, s2`), plus 3-seed consistency
   across full `5M` FineWeb, `WikiText-103`, `LAMBADA`, Python code/indentation, `16k` LM, and
   100%-frozen-clock `16k` recall.
3. **Expanded `n = 64` Strictly Disjoint `16k+` Single-Document Evaluation (Up From `n = 9`):**
   Streams 64 contiguous `>= 16,385`-token `FineWeb-Edu` documents (zero `<|endoftext|>`) strictly from
   tail shards (`>5B` tokens past `train_505M.bin`) and evaluates all 12 saved `seed=0` checkpoints +
   YaRN / `iRoPE` / `vault_mscale` variants with per-quarter `mean ± SE`.
4. **Zero-Retrain Causal `vault_mscale` Ablation on Saved Role-Split Checkpoints:**
   Directly tests whether inference-time causal vault query temperature scaling (`set_vault_mscale(True, 1024)`)
   recovers `split_ema2_rolesplit_60_4`'s `16k` LM NLL (`3.503 -> ~3.37`) without harming its
   100%-frozen-clock `16k` prose/boilerplate recall.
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

from bpe_124m import (
    CausalBPETransformer,
    ScaleLMConfig,
    build_bpe_kv_overwrite_batch,
    summarize_deep_clock_hierarchy,
)
from modal_decisive_closure import (
    _benchmark_cudagraph_decode,
    _check_bf16_prefill_vs_decode_agreement,
    _eval_full_disjoint_shard,
    _eval_lambada_openai,
    _eval_structured_code_stratified_fixed,
    _load_saved_checkpoint,
    build_bpe_indentation_tables,
    run_frozen_clock_probe_and_long_kv_eval,
)
from modal_fineweb_124m import (
    H100_RATE_PER_SEC,
    benchmark_throughput_tok_per_sec,
    evaluate_bpe_long_context_kv,
    evaluate_per_position_lm_loss,
    train_and_evaluate_bpe_arm,
)

V04_TRAIN_JOBS: List[Tuple[str, int]] = [
    ("irope_3to1", 0),
    ("split_ema2_rolesplit_60_4", 1),
    ("split_ema2_rolesplit_60_4", 2),
]

ALL_12_SEED0_ARMS: List[str] = [
    "standard_rope",
    "irope_3to1",
    "fox_dekker_scalar",
    "fixed_spiral_62_2",
    "unary_spiral_dekker_60_4",
    "v2_spiral_62_2",
    "v2_spiral_dekker_60_4",
    "v21_floor_dekker_60_4",
    "hybrid_dekker_60_4",
    "split_ema2_unary10_dekker_60_4",
    "v21_rolesplit_dekker_60_4",
    "split_ema2_rolesplit_60_4",
]


@torch.no_grad()
def evaluate_single_doc_16k_array(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    device: str,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Evaluate per-quarter NLL (`Q1..Q4`, `mean ± SE`) over `(N, T+1)` contiguous single-document token arrays."""
    model.eval()
    n_docs, doc_cols = docs_arr.shape
    seq_len = doc_cols - 1
    q = seq_len // 4
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )
    per_doc_q = np.zeros((n_docs, 4), dtype=np.float64)
    per_doc_all = np.zeros(n_docs, dtype=np.float64)
    for i in range(n_docs):
        x = torch.from_numpy(docs_arr[i, :seq_len].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(docs_arr[i, 1 : seq_len + 1].astype(np.int64)).unsqueeze(0).to(device)
        with amp_ctx:
            logits, _, _ = model(x, targets=y)
            tok_loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none").cpu().numpy()
        per_doc_all[i] = float(tok_loss.mean())
        for qi in range(4):
            per_doc_q[i, qi] = float(tok_loss[qi * q : (qi + 1) * q].mean())

    ddof = 1 if n_docs > 1 else 0
    q_means = [round(float(per_doc_q[:, qi].mean()), 4) for qi in range(4)]
    q_ses = [round(float(per_doc_q[:, qi].std(ddof=ddof) / math.sqrt(max(1, n_docs))), 4) for qi in range(4)]
    all_mean = round(float(per_doc_all.mean()), 4)
    all_se = round(float(per_doc_all.std(ddof=ddof) / math.sqrt(max(1, n_docs))), 4)
    return {
        "n_docs": int(n_docs),
        "seq_len": int(seq_len),
        "quarter_means_nats": q_means,
        "quarter_se_nats": q_ses,
        "all_mean_nats": all_mean,
        "all_se_nats": all_se,
        "q4_ppl": round(math.exp(min(20.0, q_means[3])), 2),
    }


def _student_t_two_sided_p_df2(t_stat: float) -> float:
    """Exact two-sided Student-t p-value for df = 2: 1 - |t| / sqrt(t^2 + 2)."""
    at = abs(float(t_stat))
    return float(1.0 - at / math.sqrt(at * at + 2.0))


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1 if len(arr) > 1 else 0))


def format_v04_closure_md(
    payload: Dict[str, Any],
    prior_3seed: Optional[Dict[str, Any]] = None,
    prior_rolesplit: Optional[Dict[str, Any]] = None,
) -> str:
    lines: List[str] = []
    lines.append("# State-Gated RoPE — Reviewer-2 `v0.4` Closure (`iRoPE 3:1`, 3-Seed Role-Split, `n=64` 16k Docs, Causal `vault_mscale`)\n")
    lines.append(f"- Total Modal H100 spend for `v0.4` closure: **`${payload['estimated_total_usd']:.2f}`**\n")

    # Section 1: 3-Seed Replication of split_ema2_rolesplit_60_4
    lines.append("## 1. 3-Seed Paired Replication of `split_ema2_rolesplit_60_4` (`s0, s1, s2`, `500M` tok/seed)\n")
    s0_run = None
    s0_bench = None
    s0_fk = None
    s0_16k = None
    if prior_rolesplit is not None:
        for r in prior_rolesplit.get("new_500m_runs", []):
            if r["arm"] == "split_ema2_rolesplit_60_4":
                s0_run = r
        s0_bench = prior_rolesplit.get("per_model_benchmarks", {}).get("split_ema2_rolesplit_60_4")
        s0_fk = prior_rolesplit.get("frozen_clock_kv_1k_4k_8k_16k", {}).get("split_ema2_rolesplit_60_4")
        s0_16k = prior_rolesplit.get("horizon_4k_8k_16k", {}).get("T16384", {}).get("split_ema2_rolesplit_60_4")

    rs_seeds: List[Tuple[int, Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    if s0_run is not None and s0_bench is not None and s0_fk is not None and s0_16k is not None:
        rs_seeds.append((0, s0_run, s0_bench, s0_fk, s0_16k))
    for job in payload.get("train_jobs", []):
        if job["arm"] == "split_ema2_rolesplit_60_4":
            rs_seeds.append(
                (
                    int(job["seed"]),
                    job["run_summary"],
                    job["benchmarks"],
                    job["frozen_clock_kv"],
                    job["horizon_4k_8k_16k"]["T16384"],
                )
            )
    rs_seeds.sort(key=lambda x: x[0])

    if rs_seeds:
        lines.append(
            "| Seed | `1.31M` FW NLL | Full `5M` FW (`PPL`) | `WT-103` (`PPL`) | `LAMBADA` Acc (`PPL`) | "
            "Python All (`PPL`) | 1st-Tok `>=12`-Ind | Frozen `16k` Prose Over/Unt. | Frozen `16k` Boiler Over/Unt. | `16k` Stream `Q4` |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sd, r, b, fk, t16 in rs_seeds:
            lines.append(
                f"| `s{sd}` | `{r['lm_metrics']['val_loss_nats']:.4f}` | "
                f"`{b['fineweb_full_5M_nll']:.4f}` (`{b['fineweb_full_5M_ppl']:.2f}`) | `{b['wikitext103_ppl']:.2f}` | "
                f"`{b['lambada_acc']*100:.2f}%` (`{b['lambada_ppl']:.1f}`) | "
                f"`{b['code_all_nll']:.4f}` (`{b['code_all_ppl']:.2f}`) | `{b['code_first_tok_indent12_nll']:.4f}` | "
                f"`{fk['T16384_prose_overwritten_acc']:.3f} / {fk['T16384_prose_untouched_acc']:.3f}` | "
                f"`{fk['T16384_boilerplate_overwritten_acc']:.3f} / {fk['T16384_boilerplate_untouched_acc']:.3f}` | "
                f"`{t16['stream_quarter_means_nats'][3]:.3f}` |"
            )
        if len(rs_seeds) == 3:
            v131 = [x[1]["lm_metrics"]["val_loss_nats"] for x in rs_seeds]
            v5m = [x[2]["fineweb_full_5M_nll"] for x in rs_seeds]
            vwt = [x[2]["wikitext103_ppl"] for x in rs_seeds]
            vlp = [x[2]["lambada_ppl"] for x in rs_seeds]
            vla = [x[2]["lambada_acc"] * 100.0 for x in rs_seeds]
            vpy = [x[2]["code_all_ppl"] for x in rs_seeds]
            vi12 = [x[2]["code_first_tok_indent12_nll"] for x in rs_seeds]
            vpo = [x[3]["T16384_prose_overwritten_acc"] for x in rs_seeds]
            vpu = [x[3]["T16384_prose_untouched_acc"] for x in rs_seeds]
            vbo = [x[3]["T16384_boilerplate_overwritten_acc"] for x in rs_seeds]
            vbu = [x[3]["T16384_boilerplate_untouched_acc"] for x in rs_seeds]
            vq4 = [x[4]["stream_quarter_means_nats"][3] for x in rs_seeds]
            lines.append(
                f"| **`mean ± std`** | **`{_mean_std(v131)[0]:.4f} ± {_mean_std(v131)[1]:.4f}`** | "
                f"**`{_mean_std(v5m)[0]:.4f} ± {_mean_std(v5m)[1]:.4f}`** | **`{_mean_std(vwt)[0]:.2f} ± {_mean_std(vwt)[1]:.2f}`** | "
                f"**`{_mean_std(vla)[0]:.2f}%` (`{_mean_std(vlp)[0]:.1f} ± {_mean_std(vlp)[1]:.1f}`)** | "
                f"**`{_mean_std(vpy)[0]:.2f} ± {_mean_std(vpy)[1]:.2f}`** | **`{_mean_std(vi12)[0]:.3f} ± {_mean_std(vi12)[1]:.3f}`** | "
                f"**`{_mean_std(vpo)[0]:.3f} / {_mean_std(vpu)[0]:.3f}`** | "
                f"**`{_mean_std(vbo)[0]:.3f} / {_mean_std(vbu)[0]:.3f}`** | "
                f"**`{_mean_std(vq4)[0]:.3f} ± {_mean_std(vq4)[1]:.3f}`** |"
            )
            if prior_3seed is not None:
                std_runs = sorted(
                    [r for r in prior_3seed.get("runs", []) if r["arm"] == "standard_rope"],
                    key=lambda r: int(r["seed"]),
                )
                if len(std_runs) == 3:
                    std_131 = [float(r["lm_metrics"]["val_loss_nats"]) for r in std_runs]
                    std_m, std_s = _mean_std(std_131)
                    deltas = [a - b for a, b in zip(v131, std_131)]
                    dm, ds = _mean_std(deltas)
                    t_stat = dm / (ds / math.sqrt(3.0)) if ds > 1e-12 else float("-inf")
                    p_val = _student_t_two_sided_p_df2(t_stat)
                    lines.append(
                        f"\n- **3-seed paired test vs. `standard_rope` (`{std_m:.4f} ± {std_s:.4f}`):** "
                        f"paired `Δ = {dm:.4f} ± {ds:.4f}` nats (`t = {t_stat:.2f}`, two-sided `p = {p_val:.4f}` across `3/3` seeds).\n"
                    )
        lines.append("")

    # Section 2: Modern Hybrid Baseline — iRoPE 3:1 (RoPE:NoPE)
    irope_jobs = [j for j in payload.get("train_jobs", []) if j["arm"] == "irope_3to1"]
    if irope_jobs:
        ij = irope_jobs[0]
        b = ij["benchmarks"]
        fk = ij["frozen_clock_kv"]
        tp = ij["run_summary"]["throughput"]
        t16 = ij["horizon_4k_8k_16k"]["T16384"]
        lines.append("## 2. Modern Hybrid Baseline: `irope_3to1` (`3:1` Global-RoPE:NoPE Layer Interleaving, `L3/L7/L11` NoPE, `123,587,328` Params)\n")
        lines.append(
            "| Variant (`s0`, `500M` tok) | Full `5M` FW (`PPL`) | `WT-103` (`PPL`) | `LAMBADA` Acc (`PPL`) | "
            "Python All (`PPL`) | 1st-Tok `>=12`-Ind | `T=1k / 4k` tok/s | Frozen `16k` Prose Over/Unt. | Frozen `16k` Boiler Over/Unt. | `16k` Stream `Q4` |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        lines.append(
            f"| **`irope_3to1` (raw streaming)** | `{b['fineweb_full_5M_nll']:.4f}` (`{b['fineweb_full_5M_ppl']:.2f}`) | "
            f"`{b['wikitext103_ppl']:.2f}` | `{b['lambada_acc']*100:.2f}%` (`{b['lambada_ppl']:.1f}`) | "
            f"`{b['code_all_nll']:.4f}` (`{b['code_all_ppl']:.2f}`) | `{b['code_first_tok_indent12_nll']:.4f}` | "
            f"`{tp['tok_per_sec_T1024']:,.0f} / {tp['tok_per_sec_T4096']:,.0f}` | "
            f"`{fk['T16384_prose_overwritten_acc']:.3f} / {fk['T16384_prose_untouched_acc']:.3f}` | "
            f"`{fk['T16384_boilerplate_overwritten_acc']:.3f} / {fk['T16384_boilerplate_untouched_acc']:.3f}` | "
            f"`{t16['stream_quarter_means_nats'][3]:.3f}` |"
        )
        for ext_key, label in (
            ("nope_mscale", "`irope_3to1 + nope_mscale` (Llama-4 causal streaming)"),
            ("static_yarn_plus_nope_mscale", "`irope_3to1 + static YaRN + nope_mscale` (non-streaming oracle)"),
        ):
            if ext_key in ij.get("extra_scaling_evals", {}):
                ex = ij["extra_scaling_evals"][ext_key]
                efk = ex["frozen_clock_kv"]
                eq4 = ex["stream_16k"]["stream_quarter_means_nats"][3]
                lines.append(
                    f"| {label} | *(same ckpt)* | — | — | — | — | — | "
                    f"`{efk['T16384_prose_overwritten_acc']:.3f} / {efk['T16384_prose_untouched_acc']:.3f}` | "
                    f"`{efk['T16384_boilerplate_overwritten_acc']:.3f} / {efk['T16384_boilerplate_untouched_acc']:.3f}` | "
                    f"`{eq4:.3f}` |"
                )
        lines.append("")

    # Section 3: Causal vault_mscale Zero-Retrain Ablation
    vm = payload.get("vault_mscale_ablation", {})
    if vm:
        # Also pull s1/s2 paired frozen-clock vault_mscale evaluations from train_jobs when absent in vault_mscale_ablation
        job_vm_fk: Dict[str, Dict[str, Any]] = {}
        for j in payload.get("train_jobs", []):
            if j["arm"] == "split_ema2_rolesplit_60_4" and "vault_mscale_on" in j.get("extra_scaling_evals", {}):
                job_vm_fk[f"split_ema2_rolesplit_60_4_s{j['seed']}"] = {
                    "off": j["frozen_clock_kv"],
                    "on": j["extra_scaling_evals"]["vault_mscale_on"]["frozen_clock_kv"],
                }
        lines.append("## 3. Zero-Retrain Causal `vault_mscale` Ablation (`set_vault_mscale(True, orig_max_len=1024)`)\n")
        lines.append(
            "| Checkpoint | `vault_mscale` | `16k` Stream `Q1..Q4` | `n=64` Single-Doc `Q4 ± SE` | "
            "Frozen `4k` Prose Over/Unt. | Frozen `8k` Prose Over/Unt. | Frozen `16k` Prose Over/Unt. | Frozen `16k` Boiler Over/Unt. |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for ckpt_label, res in vm.items():
            for mode_k, flag_s in (("off", "`False` (raw)"), ("on", "**`True` (`α=0.1`)**")):
                if mode_k not in res:
                    continue
                r = res[mode_k]
                sq = " / ".join(f"{v:.3f}" for v in r["stream_16k"]["stream_quarter_means_nats"])
                dq = r["single_doc_n64"]
                fk = r.get("frozen_clock_kv") or job_vm_fk.get(ckpt_label, {}).get(mode_k)
                fk4 = f"`{fk['T4096_prose_overwritten_acc']:.3f} / {fk['T4096_prose_untouched_acc']:.3f}`" if fk else "—"
                fk8 = f"`{fk['T8192_prose_overwritten_acc']:.3f} / {fk['T8192_prose_untouched_acc']:.3f}`" if fk else "—"
                fk16p = f"`{fk['T16384_prose_overwritten_acc']:.3f} / {fk['T16384_prose_untouched_acc']:.3f}`" if fk else "—"
                fk16b = f"`{fk['T16384_boilerplate_overwritten_acc']:.3f} / {fk['T16384_boilerplate_untouched_acc']:.3f}`" if fk else "—"
                lines.append(
                    f"| `{ckpt_label}` | {flag_s} | `{sq}` | `{dq['quarter_means_nats'][3]:.4f} ± {dq['quarter_se_nats'][3]:.4f}` | "
                    f"{fk4} | {fk8} | {fk16p} | {fk16b} |"
                )
        lines.append("")

    # Section 4: Expanded n=64 Disjoint 16k Single-Document LM Table
    n64 = payload.get("single_doc_16k_n64", {})
    if n64:
        n_docs = next(iter(n64.values()))["n_docs"]
        lines.append(f"## 4. Expanded Disjoint `16k+` Contiguous Single-Document LM Evaluation (`n = {n_docs}` Docs, Zero `<|endoftext|>`)\n")
        lines.append("| Model / Inference Mode (`seed=0` unprobed) | `Q1` (`0..4k`) | `Q2` (`4k..8k`) | `Q3` (`8k..12k`) | `Q4 ± SE` (`12k..16k`) | `Q4 PPL` | Full `16k` Mean |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for label, d in n64.items():
            qm = d["quarter_means_nats"]
            qs = d["quarter_se_nats"]
            lines.append(
                f"| `{label}` | `{qm[0]:.4f}` | `{qm[1]:.4f}` | `{qm[2]:.4f}` | "
                f"**`{qm[3]:.4f} ± {qs[3]:.4f}`** | `{d['q4_ppl']:.2f}` | `{d['all_mean_nats']:.4f}` |"
            )
        lines.append("")

    return "\n".join(lines)


def run_local_smoke() -> None:
    """Verify `irope_3to1`, `vault_mscale`, `evaluate_single_doc_16k_array`, and `df=2` paired stats locally on CPU."""
    cfg_124m = ScaleLMConfig()
    with torch.device("meta"):
        p_std = CausalBPETransformer(cfg_124m, arm="standard_rope").count_parameters()
        m_ir = CausalBPETransformer(cfg_124m, arm="irope_3to1")
        assert m_ir.count_parameters() == p_std
        assert [i for i, b in enumerate(m_ir.blocks) if b.attn.arm == "standard_nope"] == [3, 7, 11]

    cfg_mini = ScaleLMConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=4, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    rng = np.random.default_rng(7)
    fake_docs = rng.integers(5, 110, size=(4, 65), dtype=np.uint16)
    m_ir_cpu = CausalBPETransformer(cfg_mini, arm="irope_3to1").eval()
    res_ir = evaluate_single_doc_16k_array(m_ir_cpu, fake_docs, device="cpu", use_bf16=False)
    assert res_ir["n_docs"] == 4 and len(res_ir["quarter_means_nats"]) == 4

    m_rs_cpu = CausalBPETransformer(cfg_mini, arm="split_ema2_rolesplit_60_4").eval()
    x_smoke = torch.from_numpy(fake_docs[:, :64].astype(np.int64))
    y_smoke = torch.from_numpy(fake_docs[:, 1:65].astype(np.int64))
    with torch.no_grad():
        lg_off, _, _ = m_rs_cpu(x_smoke, targets=y_smoke)
    r_off = evaluate_single_doc_16k_array(m_rs_cpu, fake_docs, device="cpu", use_bf16=False)
    m_rs_cpu.set_vault_mscale(True, orig_max_len=16, coeff=0.1)
    with torch.no_grad():
        lg_on, _, _ = m_rs_cpu(x_smoke, targets=y_smoke)
    r_on = evaluate_single_doc_16k_array(m_rs_cpu, fake_docs, device="cpu", use_bf16=False)
    assert r_off["quarter_means_nats"][0] == r_on["quarter_means_nats"][0]
    assert (lg_on[:, :16] - lg_off[:, :16]).abs().max().item() < 1e-6
    assert (lg_on[:, 16:] - lg_off[:, 16:]).abs().max().item() > 1e-5
    p_check = _student_t_two_sided_p_df2(-11.9)
    assert abs(p_check - 0.0070) < 1e-4
    print(f"[smoke] v0.4 closure verified locally (iRoPE 124M params={p_std:,d}, p(-11.9)={p_check:.4f})")


try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False

if HAS_MODAL:
    app = modal.App("state-gated-rope-reviewer2-v04-closure")
    data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "datasets", "numpy", "huggingface_hub", "pyarrow")
        .add_local_python_source("bpe_124m")
        .add_local_python_source("modal_fineweb_124m")
        .add_local_python_source("modal_decisive_closure")
    )

    @app.function(image=image, cpu=8.0, memory=16384, volumes={"/cache": data_vol}, timeout=1800)
    def prepare_disjoint_16k_single_docs(n_docs: int = 64, seq_len: int = 16384) -> Dict[str, Any]:
        """Collect `n_docs` strictly disjoint `>=16,385`-token single FineWeb-Edu docs from tail shards (>5B tokens past train)."""
        import tiktoken
        from datasets import load_dataset
        from huggingface_hub import HfApi

        data_vol.reload()
        cache_dir = Path("/cache/fineweb_edu_gpt2")
        cache_dir.mkdir(parents=True, exist_ok=True)
        npy_path = cache_dir / f"val_single_doc_16k_n{n_docs}.npy"
        meta_path = cache_dir / f"val_single_doc_16k_n{n_docs}_meta.json"
        if npy_path.exists() and meta_path.exists():
            arr = np.load(npy_path)
            if arr.shape == (n_docs, seq_len + 1):
                meta = json.loads(meta_path.read_text())
                meta["cached"] = True
                return meta

        enc = tiktoken.get_encoding("gpt2")
        eot = enc.eot_token
        min_toks = seq_len + 1
        # Fast char-length prefilter: 16,385 GPT-2 BPE tokens is almost always >= 48,000 chars
        min_chars = 42_000

        source_shards: List[str] = []
        try:
            api = HfApi()
            all_files = sorted(
                f for f in api.list_repo_files("HuggingFaceFW/fineweb-edu", repo_type="dataset")
                if f.startswith("sample/10BT/") and f.endswith(".parquet")
            )
            # train_505M.bin + val_5M.bin only consumed the first ~510M tokens (shard 000).
            # Starting from the second half of sample/10BT guarantees >5B tokens separation.
            tail_files = all_files[max(2, len(all_files) // 2) :]
            source_shards = tail_files
            data_urls = [f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/{f}" for f in tail_files]
            ds = load_dataset("parquet", data_files=data_urls, split="train", streaming=True)
        except Exception as exc:
            print(f"[docs] Falling back to streaming skip(2_000_000): {exc}", flush=True)
            source_shards = ["streaming:skip_2000000"]
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True).skip(2_000_000)

        collected: List[np.ndarray] = []
        doc_lens: List[int] = []
        scanned = 0
        t0 = time.time()
        for row in ds:
            scanned += 1
            txt = row.get("text", "")
            if len(txt) < min_chars:
                continue
            toks = enc.encode_ordinary(txt)
            if len(toks) >= min_toks:
                arr = np.asarray(toks[:min_toks], dtype=np.uint16)
                if np.any(arr == eot):
                    continue
                collected.append(arr)
                doc_lens.append(len(toks))
                if len(collected) % 16 == 0 or len(collected) == n_docs:
                    print(
                        f"[docs] Collected {len(collected)}/{n_docs} disjoint 16k+ docs "
                        f"(scanned={scanned:,d}, elapsed={time.time()-t0:.1f}s)",
                        flush=True,
                    )
                if len(collected) >= n_docs:
                    break

        assert len(collected) == n_docs, f"Only collected {len(collected)} / {n_docs} 16k+ documents"
        stacked = np.stack(collected, axis=0)
        assert not np.any(stacked == eot), "Found unexpected EOT token in single-doc 16k array"
        np.save(npy_path, stacked)
        meta = {
            "n_docs": int(n_docs),
            "seq_len": int(seq_len),
            "shape": list(stacked.shape),
            "scanned_rows": int(scanned),
            "source_shards": source_shards[:4],
            "n_source_shards": len(source_shards),
            "min_orig_doc_tokens": int(min(doc_lens)),
            "median_orig_doc_tokens": int(np.median(doc_lens)),
            "max_orig_doc_tokens": int(max(doc_lens)),
            "sha256": hashlib.sha256(stacked.tobytes()).hexdigest(),
            "elapsed_sec": round(time.time() - t0, 1),
            "cached": False,
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        data_vol.commit()
        return meta

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=7200)
    def train_and_audit_v04_arm(
        arm: str,
        seed: int = 0,
        max_arm_seconds: float = 2400.0,
        force_retrain: bool = False,
    ) -> Dict[str, Any]:
        """Train (or resume saved 7,630-step pure unprobed checkpoint) AND run full unprobed + frozen-clock `16k` audit on H100."""
        import tiktoken
        from datasets import load_dataset

        t_total0 = time.time()
        data_vol.reload()
        cache_dir = Path("/cache/fineweb_edu_gpt2")
        train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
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
        if ckpt_path.exists() and not force_retrain:
            torch.set_float32_matmul_precision("high")
            ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if int(ckpt_obj["completed_steps"]) != 7630:
                raise RuntimeError(
                    f"Incomplete checkpoint {ckpt_path}: completed_steps={ckpt_obj['completed_steps']} != 7630"
                )
            print(
                f"[{arm} s{seed}] Resuming saved {ckpt_obj['completed_steps']}-step pure unprobed H100 checkpoint "
                f"(val_loss={ckpt_obj['lm_metrics']['val_loss_nats']:.4f})",
                flush=True,
            )
            raw_m = CausalBPETransformer(cfg, arm=arm).to("cuda")
            raw_m.load_state_dict(
                {k: v.float() if v.is_floating_point() else v for k, v in ckpt_obj["state_dict"].items()},
                strict=True,
            )
            comp_m = torch.compile(raw_m)
            tps_1k = benchmark_throughput_tok_per_sec(comp_m, seq_len=1024, batch_size=32, device="cuda", use_bf16=True)
            tps_1k_e = benchmark_throughput_tok_per_sec(raw_m, seq_len=1024, batch_size=16, device="cuda", use_bf16=True)
            tps_4k = benchmark_throughput_tok_per_sec(comp_m, seq_len=4096, batch_size=8, device="cuda", use_bf16=True)
            tps_4k_e = benchmark_throughput_tok_per_sec(raw_m, seq_len=4096, batch_size=4, device="cuda", use_bf16=True)
            run_summary = {
                "arm": arm,
                "seed": seed,
                "params": int(ckpt_obj["params"]),
                "d_ff": int(ckpt_obj["d_ff"]),
                "completed_steps": int(ckpt_obj["completed_steps"]),
                "lm_metrics": ckpt_obj["lm_metrics"],
                "throughput": {
                    "tok_per_sec_T1024": tps_1k,
                    "eager_tok_per_sec_T1024": tps_1k_e,
                    "tok_per_sec_T4096": tps_4k,
                    "eager_tok_per_sec_T4096": tps_4k_e,
                },
                "resumed_ckpt": True,
            }
            del comp_m, raw_m
            torch.cuda.empty_cache()
        else:
            run_summary = train_and_evaluate_bpe_arm(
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
            if int(run_summary["completed_steps"]) != 7630:
                if ckpt_path.exists():
                    ckpt_path.unlink()
                raise RuntimeError(
                    f"[{arm} s{seed}] Training stopped early at {run_summary['completed_steps']}/7630 steps "
                    f"(increase max_arm_seconds to complete full 500M-token run)."
                )
            data_vol.commit()
            print(
                f"[{arm} s{seed}] Trained & saved pure checkpoint: val_loss={run_summary['lm_metrics']['val_loss_nats']:.4f}, "
                f"T1024={run_summary['throughput']['tok_per_sec_T1024']:,.0f} tok/s",
                flush=True,
            )

        # Unified audit on the pure unprobed checkpoint (bit-identical tokenization & protocol to decisive/rolesplit closure!)
        enc = tiktoken.get_encoding("gpt2")
        indent_tables = build_bpe_indentation_tables(enc, enc.eot_token)
        lambada_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)

        m_unprobed = _load_saved_checkpoint(ckpt_path, device="cuda", dtype=torch.bfloat16)
        m_unprobed.set_rope_scaling("none", 1024)

        fw5 = _eval_full_disjoint_shard(m_unprobed, val_mm, seq_len=1024, device="cuda")
        wt = _eval_full_disjoint_shard(m_unprobed, wt_tokens, seq_len=1024, device="cuda")
        lam = _eval_lambada_openai(m_unprobed, enc, lambada_rows, "cuda")
        code = _eval_structured_code_stratified_fixed(m_unprobed, code_mm, indent_tables, seq_len=1024, device="cuda")
        agree = _check_bf16_prefill_vs_decode_agreement(m_unprobed, val_mm, device="cuda")
        cg1 = _benchmark_cudagraph_decode(m_unprobed, batch_size=1, prefill_len=1024, gen_len=256, device="cuda")
        cg32 = _benchmark_cudagraph_decode(m_unprobed, batch_size=32, prefill_len=1024, gen_len=256, device="cuda")

        benchmarks = {
            "d_ff": int(m_unprobed.d_ff),
            "params": int(m_unprobed.count_parameters()),
            "fineweb_full_5M_nll": fw5["nll_nats"],
            "fineweb_full_5M_ppl": fw5["ppl"],
            "wikitext103_nll": wt["nll_nats"],
            "wikitext103_ppl": wt["ppl"],
            **lam,
            **code,
            **agree,
            "cudagraph_B1_tok_s": cg1["cudagraph_tok_per_sec"],
            "cudagraph_B32_tok_s": cg32["cudagraph_tok_per_sec"],
        }

        horizon: Dict[str, Any] = {}
        for T_ext, n_seqs, bs in [(4096, 128, 4), (8192, 64, 2), (16384, 32, 1)]:
            horizon[f"T{T_ext}"] = evaluate_per_position_lm_loss(
                m_unprobed, val_mm, seq_len=T_ext, batch_size=bs, n_seqs=n_seqs, device="cuda", use_bf16=True
            )

        m_probed, frozen_kv = run_frozen_clock_probe_and_long_kv_eval(
            unprobed_model=m_unprobed,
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

        # Extra fair inference-scaling comparisons on the exact same checkpoints/probes
        extra_scaling_evals: Dict[str, Any] = {}
        if arm == "irope_3to1":
            # 1) Llama-4 causal NoPE query temperature scaling (append-only streaming)
            m_unprobed.set_nope_mscale(True, orig_max_len=1024, beta=0.1)
            st_nm = evaluate_per_position_lm_loss(m_unprobed, val_mm, seq_len=16384, batch_size=1, n_seqs=32, device="cuda", use_bf16=True)
            m_probed.set_nope_mscale(True, orig_max_len=1024, beta=0.1)
            kv_nm = evaluate_bpe_long_context_kv(
                m_probed, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(4096, 8192, 16384), batch_size=16, n_eval=128, device="cuda", use_bf16=True
            )
            extra_scaling_evals["nope_mscale"] = {"stream_16k": st_nm, "frozen_clock_kv": kv_nm}

            # 2) Oracle non-streaming: static YaRN on RoPE layers + Llama-4 nope_mscale on NoPE layers
            m_unprobed.set_rope_scaling("yarn", orig_max_len=1024)
            st_yn = evaluate_per_position_lm_loss(m_unprobed, val_mm, seq_len=16384, batch_size=1, n_seqs=32, device="cuda", use_bf16=True)
            m_probed.set_rope_scaling("yarn", orig_max_len=1024)
            kv_yn = evaluate_bpe_long_context_kv(
                m_probed, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(4096, 8192, 16384), batch_size=16, n_eval=128, device="cuda", use_bf16=True
            )
            extra_scaling_evals["static_yarn_plus_nope_mscale"] = {"stream_16k": st_yn, "frozen_clock_kv": kv_yn}
            m_unprobed.set_rope_scaling("none", 1024)
            m_unprobed.set_nope_mscale(False)
            m_probed.set_rope_scaling("none", 1024)
            m_probed.set_nope_mscale(False)
        elif arm == "split_ema2_rolesplit_60_4":
            m_unprobed.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
            st_vm = evaluate_per_position_lm_loss(m_unprobed, val_mm, seq_len=16384, batch_size=1, n_seqs=32, device="cuda", use_bf16=True)
            m_probed.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
            kv_vm = evaluate_bpe_long_context_kv(
                m_probed, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(4096, 8192, 16384), batch_size=16, n_eval=128, device="cuda", use_bf16=True
            )
            extra_scaling_evals["vault_mscale_on"] = {"stream_16k": st_vm, "frozen_clock_kv": kv_vm}
            m_unprobed.set_vault_mscale(False)
            m_probed.set_vault_mscale(False)

        elapsed_total = time.time() - t_total0
        usd = elapsed_total * H100_RATE_PER_SEC
        print(
            f"[{arm} s{seed}] DONE in {elapsed_total:.1f}s (~${usd:.2f}) | "
            f"FW5M={benchmarks['fineweb_full_5M_nll']:.4f} WT103={benchmarks['wikitext103_ppl']:.2f} "
            f"LAM={benchmarks['lambada_ppl']:.1f} Py={benchmarks['code_all_ppl']:.2f} "
            f"Ind12={benchmarks['code_first_tok_indent12_nll']:.3f} "
            f"Frozen16k={frozen_kv['T16384_prose_overwritten_acc']:.3f}/{frozen_kv['T16384_prose_untouched_acc']:.3f}",
            flush=True,
        )
        res_obj = {
            "arm": arm,
            "seed": int(seed),
            "elapsed_sec": round(elapsed_total, 1),
            "estimated_usd": round(usd, 3),
            "run_summary": run_summary,
            "benchmarks": benchmarks,
            "horizon_4k_8k_16k": horizon,
            "frozen_clock_kv": frozen_kv,
            "extra_scaling_evals": extra_scaling_evals,
        }
        res_dir = Path("/cache/results")
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / f"{arm}_v04_s{seed}.json").write_text(json.dumps(res_obj, indent=2))
        data_vol.commit()
        return res_obj

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=3600)
    def audit_expanded_16k_and_vault_mscale(n_docs: int = 64) -> Dict[str, Any]:
        """Run n=64 disjoint 16k single-doc audit across all 12 checkpoints + zero-retrain causal vault_mscale ablation."""
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(7777)
        t0 = time.time()
        data_vol.reload()
        cache_dir = Path("/cache/fineweb_edu_gpt2")
        train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        cues = json.loads((cache_dir / "cues_meta.json").read_text())
        docs_arr = np.load(cache_dir / f"val_single_doc_16k_n{n_docs}.npy")
        assert docs_arr.shape == (n_docs, 16385), f"Unexpected docs_arr shape {docs_arr.shape}"

        single_doc_n64: Dict[str, Any] = {}
        vault_mscale_ablation: Dict[str, Any] = {}

        # 1. Evaluate all 12 seed=0 checkpoints + YaRN / Dynamic-YaRN / iRoPE scaling / vault_mscale on n=64 16k docs
        for arm in ALL_12_SEED0_ARMS:
            ckpt = Path(f"/cache/checkpoints/{arm}_124m_7630steps_s0.pt")
            if not ckpt.exists():
                raise FileNotFoundError(f"[n64] Missing required checkpoint {ckpt}")
            m = _load_saved_checkpoint(ckpt, device="cuda", dtype=torch.bfloat16)
            res = evaluate_single_doc_16k_array(m, docs_arr, device="cuda", use_bf16=True)
            single_doc_n64[arm] = res
            print(f"[n64] {arm:34s}: Q4={res['quarter_means_nats'][3]:.4f} ± {res['quarter_se_nats'][3]:.4f}", flush=True)

            if arm == "standard_rope":
                for mode, label in (("yarn", "standard_rope_static_yarn"), ("true_dynamic_yarn", "standard_rope_true_dynamic_yarn")):
                    m.set_rope_scaling(mode, orig_max_len=1024)
                    r_sc = evaluate_single_doc_16k_array(m, docs_arr, device="cuda", use_bf16=True)
                    single_doc_n64[label] = r_sc
                    print(f"[n64] {label:34s}: Q4={r_sc['quarter_means_nats'][3]:.4f} ± {r_sc['quarter_se_nats'][3]:.4f}", flush=True)
                m.set_rope_scaling("none", 1024)

            elif arm == "irope_3to1":
                m.set_nope_mscale(True, orig_max_len=1024, beta=0.1)
                r_nm = evaluate_single_doc_16k_array(m, docs_arr, device="cuda", use_bf16=True)
                single_doc_n64["irope_3to1_nope_mscale"] = r_nm
                print(f"[n64] {'irope_3to1_nope_mscale':34s}: Q4={r_nm['quarter_means_nats'][3]:.4f} ± {r_nm['quarter_se_nats'][3]:.4f}", flush=True)
                m.set_rope_scaling("yarn", orig_max_len=1024)
                r_yn = evaluate_single_doc_16k_array(m, docs_arr, device="cuda", use_bf16=True)
                single_doc_n64["irope_3to1_static_yarn_nope_mscale"] = r_yn
                print(f"[n64] {'irope_3to1_static_yarn_nope_mscale':34s}: Q4={r_yn['quarter_means_nats'][3]:.4f} ± {r_yn['quarter_se_nats'][3]:.4f}", flush=True)
                m.set_rope_scaling("none", 1024)
                m.set_nope_mscale(False)

            elif arm in ("v21_rolesplit_dekker_60_4", "split_ema2_rolesplit_60_4"):
                st_off = evaluate_per_position_lm_loss(m, val_mm, seq_len=16384, batch_size=1, n_seqs=32, device="cuda", use_bf16=True)
                m.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
                r_on = evaluate_single_doc_16k_array(m, docs_arr, device="cuda", use_bf16=True)
                st_on = evaluate_per_position_lm_loss(m, val_mm, seq_len=16384, batch_size=1, n_seqs=32, device="cuda", use_bf16=True)
                single_doc_n64[f"{arm}_vault_mscale"] = r_on
                print(
                    f"[n64] {arm + '_vault_mscale':34s}: Q4={r_on['quarter_means_nats'][3]:.4f} ± {r_on['quarter_se_nats'][3]:.4f} "
                    f"| stream Q4 {st_off['stream_quarter_means_nats'][3]:.4f} -> {st_on['stream_quarter_means_nats'][3]:.4f}",
                    flush=True,
                )
                m.set_vault_mscale(False)

                # Paired frozen-clock 4k/8k/16k KV recall with vault_mscale False vs True on the exact same probed weights
                m_probed, fk_off = run_frozen_clock_probe_and_long_kv_eval(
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
                m_probed.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
                fk_on = evaluate_bpe_long_context_kv(
                    m_probed,
                    val_tokens=val_mm,
                    cue_bundle=cues,
                    seq_lengths=(1024, 4096, 8192, 16384),
                    batch_size=16,
                    n_eval=128,
                    device="cuda",
                    use_bf16=True,
                )
                m_probed.set_vault_mscale(False)
                vault_mscale_ablation[f"{arm}_s0"] = {
                    "off": {"stream_16k": st_off, "single_doc_n64": res, "frozen_clock_kv": fk_off},
                    "on": {"stream_16k": st_on, "single_doc_n64": r_on, "frozen_clock_kv": fk_on},
                }
                del m_probed

            del m
            torch.cuda.empty_cache()

        # Also check s1, s2 split_ema2_rolesplit_60_4 on n=64 docs (off & on) for 3-seed n=64 consistency
        for sd in (1, 2):
            ckpt = Path(f"/cache/checkpoints/split_ema2_rolesplit_60_4_124m_7630steps_s{sd}.pt")
            if not ckpt.exists():
                raise FileNotFoundError(f"[n64] Missing required role-split replication checkpoint {ckpt}")
            m = _load_saved_checkpoint(ckpt, device="cuda", dtype=torch.bfloat16)
            r_off = evaluate_single_doc_16k_array(m, docs_arr, device="cuda", use_bf16=True)
            st_off = evaluate_per_position_lm_loss(m, val_mm, seq_len=16384, batch_size=1, n_seqs=32, device="cuda", use_bf16=True)
            m.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
            r_on = evaluate_single_doc_16k_array(m, docs_arr, device="cuda", use_bf16=True)
            st_on = evaluate_per_position_lm_loss(m, val_mm, seq_len=16384, batch_size=1, n_seqs=32, device="cuda", use_bf16=True)
            vault_mscale_ablation[f"split_ema2_rolesplit_60_4_s{sd}"] = {
                "off": {"stream_16k": st_off, "single_doc_n64": r_off},
                "on": {"stream_16k": st_on, "single_doc_n64": r_on},
            }
            del m
            torch.cuda.empty_cache()

        elapsed = time.time() - t0
        usd = elapsed * H100_RATE_PER_SEC
        print(f"[n64+vm] Completed in {elapsed:.1f}s (~${usd:.2f})", flush=True)
        return {
            "elapsed_sec": round(elapsed, 1),
            "estimated_usd": round(usd, 3),
            "single_doc_16k_n64": single_doc_n64,
            "vault_mscale_ablation": vault_mscale_ablation,
        }

    @app.local_entrypoint()
    def main(max_arm_seconds: float = 2400.0, force_retrain: bool = False, n_docs: int = 64) -> None:
        print(
            f"Launching Reviewer-2 v0.4 closure: 3x H100 parallel ({V04_TRAIN_JOBS}) + "
            f"CPU n={n_docs} disjoint 16k doc prep + 1x H100 expanded 16k/vault_mscale audit...",
            flush=True,
        )
        # Launch CPU doc preparation in parallel with the 3 H100 train+audit workers!
        doc_handle = prepare_disjoint_16k_single_docs.spawn(n_docs=n_docs, seq_len=16384)
        train_handles = [
            train_and_audit_v04_arm.spawn(arm=arm, seed=sd, max_arm_seconds=max_arm_seconds, force_retrain=force_retrain)
            for arm, sd in V04_TRAIN_JOBS
        ]
        doc_meta = doc_handle.get()
        print(f"[main] Disjoint 16k single-doc shard ready: {doc_meta}", flush=True)
        train_results = [h.get() for h in train_handles]

        # Now all 12 seed=0 + s1/s2 checkpoints are committed on the Modal volume; run expanded n=64 + vault_mscale audit
        audit_res = audit_expanded_16k_and_vault_mscale.remote(n_docs=n_docs)

        total_usd = sum(float(r["estimated_usd"]) for r in train_results) + float(audit_res["estimated_usd"])
        payload: Dict[str, Any] = {
            "estimated_total_usd": round(total_usd, 2),
            "disjoint_16k_docs_meta": doc_meta,
            "train_jobs": train_results,
            "single_doc_16k_n64": audit_res["single_doc_16k_n64"],
            "vault_mscale_ablation": audit_res["vault_mscale_ablation"],
            "expanded_audit_elapsed_sec": audit_res["elapsed_sec"],
            "expanded_audit_usd": audit_res["estimated_usd"],
        }

        out_dir = _REPO_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "reviewer2_v04_closure_124m.json"
        md_path = out_dir / "reviewer2_v04_closure_124m.md"
        json_path.write_text(json.dumps(payload, indent=2))

        p3_path = out_dir / "fineweb_124m_all_9runs_4p5B.json"
        prs_path = out_dir / "rolesplit_closure_124m.json"
        prior_3seed = json.loads(p3_path.read_text()) if p3_path.exists() else None
        prior_rolesplit = json.loads(prs_path.read_text()) if prs_path.exists() else None

        md_text = format_v04_closure_md(payload, prior_3seed=prior_3seed, prior_rolesplit=prior_rolesplit)
        md_path.write_text(md_text)
        print(f"\nSaved:\n  {json_path}\n  {md_path}\nTotal H100 spend: ${total_usd:.2f}\n")
        print(md_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reviewer-2 v0.4 Closure Local Smoke")
    parser.add_argument("--smoke", action="store_true", help="Run CPU smoke verification")
    args = parser.parse_args()
    if args.smoke:
        run_local_smoke()
    else:
        print("Use `modal run modal_reviewer2_v04_closure.py` for H100 execution, or `--smoke` for CPU verification.")
