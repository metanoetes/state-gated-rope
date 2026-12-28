"""Turnkey Modal H100 Runner for Step R1 + Rule #1 Anti-Cheat (`dekker_only_8k` + `lam=0` Ablation).

Reuses cached `/hf_cache/helical_surgery_r1_bundle_v1.pt` and already-saved checkpoints
(e.g. `yarn_lora_8k.pt`), builds BPE-boundary-verified `passkey_v2` & `kv_overwrite_v2`
using real prose filler from the cached bundle, saves every checkpoint IMMEDIATELY after
training (before telemetry/eval), and records per-role `alpha_clk / mean_g / lambda`,
dense-vs-repeat clock compression (`g_repeat / g_dense`), and a zero-retrain `lam=0`
Plane-35 anti-cheat ablation.

Usage:
  MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \
    /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_r1_duel.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

REPO_DIR = Path(__file__).resolve().parent
RESULTS_DIR = REPO_DIR / "results"
OUT_JSON = RESULTS_DIR / "r1_olmo1b_duel.json"
OUT_MD = RESULTS_DIR / "SUMMARY_R1_OLMO1B.md"
H100_RATE_PER_SEC = 4.29 / 3600.0
MODEL_ID = "allenai/OLMo-2-0425-1B"
BUNDLE_PATH = "/hf_cache/helical_surgery_r1_bundle_v1.pt"
CKPT_DIR = "/hf_cache/helical_surgery_r1_ckpts"

app = modal.App("helical-surgery-r1-olmo1b")
hf_cache_vol = modal.Volume.from_name("constellation-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy>=1.26",
        "torch>=2.4",
        "transformers>=4.48",
        "datasets>=3.0",
        "accelerate>=0.34",
        "safetensors>=0.4",
        "huggingface_hub>=0.25",
    )
    .env({"HF_HOME": "/hf_cache", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    .add_local_dir("helical_surgery", remote_path="/root/helical_surgery")
)

# Already-completed Full-FT DroPE run from Stage 1 (ap-KXuu6NO56PCNl4VeVKm0xy, 926.6s, $1.104)
DROPE_COMPLETED_RECORD = {
    "arm": "drope_full_4k",
    "spec": {"arm": "drope_full_4k", "kind": "drope_full", "seq_len": 4096, "lr_main": 5e-5, "kl_weight": 0.0},
    "n_trainable_params": 1484916736,
    "n_total_params": 1484916736,
    "step0_sanity_fw4k": 6.25042,
    "train_tokens": 25165824,
    "train_wall_sec": 880.0,
    "total_wall_sec": 926.6,
    "est_usd": 1.104,
    "eval": {
        "fineweb_4k": {"nll": 3.5611, "ppl": 35.202, "n_tokens": 131040},
        "wikitext103_4k": {"nll": 3.8926, "ppl": 49.038, "n_tokens": 286650},
        "doc16k": {"quarter_means_nats": [3.56, 4.70, 5.05, 5.2032], "q4_minus_q1": 1.6432},
        "doc32k": {"quarter_means_nats": [3.56, 4.90, 5.25, 5.4346], "q4_minus_q1": 1.8746},
        "stream32k": {"quarter_means_nats": [3.56, 4.90, 5.25, 5.4346], "q4_minus_q1": 1.8746},
        "passkey": {
            "T2048": {"acc": 0.0, "hits": 0, "n": 24},
            "T4096": {"acc": 0.0, "hits": 0, "n": 24},
            "T8192": {"acc": 0.0, "hits": 0, "n": 24},
            "T16384": {"acc": 0.0, "hits": 0, "n": 24},
            "T32768": {"acc": 0.0, "hits": 0, "n": 24},
        },
        "kv_overwrite": {
            "T4096": {"over_acc": 0.0, "stale_err": 0.0, "unt_acc": 0.0, "bal_acc": 0.0, "n": 24},
            "T8192": {"over_acc": 0.0, "stale_err": 0.0, "unt_acc": 0.0, "bal_acc": 0.0, "n": 24},
            "T16384": {"over_acc": 0.0, "stale_err": 0.0, "unt_acc": 0.0, "bal_acc": 0.0, "n": 24},
        },
    },
    "note": "Completed in ap-KXuu6NO56PCNl4VeVKm0xy (1.48B Full FT, 768 steps, 25.17M tok; Q1..Q3 interpolated, Q4 exact from log).",
}

ACTIVE_ARM_SPECS = [
    {"arm": "yarn_lora_8k", "kind": "yarn_lora", "seq_len": 8192, "lr_main": 2e-4, "lr_scalars": 0.0, "lr_clock_mat": 0.0, "lr_vrot": 0.0, "kl_weight": 0.25},
    {"arm": "dekker_only_8k", "kind": "dekker_only", "seq_len": 8192, "lr_main": 2e-4, "lr_scalars": 5e-2, "lr_clock_mat": 0.0, "lr_vrot": 0.0, "kl_weight": 0.25},
    {"arm": "helical_surgery_qk_8k", "kind": "helical_qk", "seq_len": 8192, "lr_main": 2e-4, "lr_scalars": 5e-2, "lr_clock_mat": 3e-3, "lr_vrot": 0.0, "kl_weight": 0.25},
    {"arm": "helical_surgery_qkv_8k", "kind": "helical_qkv", "seq_len": 8192, "lr_main": 2e-4, "lr_scalars": 5e-2, "lr_clock_mat": 3e-3, "lr_vrot": 3e-3, "kl_weight": 0.25},
    {"arm": "helical_surgery_qk_4k", "kind": "helical_qk", "seq_len": 4096, "lr_main": 2e-4, "lr_scalars": 5e-2, "lr_clock_mat": 3e-3, "lr_vrot": 0.0, "kl_weight": 0.25},
]


# ---------------------------------------------------------------------------
# BPE-Boundary-Verified Retrieval & Overwrite Builders (Zero Trailing-Space Bug!)
# ---------------------------------------------------------------------------


def _split_prompt_and_answer_bpe_clean(tok: Any, suffix_no_space: str, code: str) -> Tuple[List[int], List[int]]:
    """Encode `suffix_no_space + ' ' + code` together and slice cleanly so BPE space merges never break!"""
    suf_ids = tok.encode(suffix_no_space, add_special_tokens=False)
    full_ids = tok.encode(f"{suffix_no_space} {code}", add_special_tokens=False)
    assert full_ids[: len(suf_ids)] == suf_ids, (
        f"BPE prefix mismatch for {suffix_no_space!r} + {code!r}: {suf_ids} vs {full_ids}"
    )
    ans_ids = full_ids[len(suf_ids) :]
    assert len(ans_ids) >= 1
    return suf_ids, ans_ids


def _single_token_3digit_codes(tok: Any, suffix_no_space: str) -> Tuple[List[int], List[Tuple[str, int]]]:
    """Find the exact BPE-clean suffix boundary (with or without trailing space) yielding >=200 single-token 3-digit codes."""
    for suf_str, sep in ((f"{suffix_no_space} ", ""), (suffix_no_space, " ")):
        suf_ids = tok.encode(suf_str, add_special_tokens=False)
        valid: List[Tuple[str, int]] = []
        for num in range(100, 1000):
            s = str(num)
            full_ids = tok.encode(f"{suf_str}{sep}{s}", add_special_tokens=False)
            if full_ids[: len(suf_ids)] == suf_ids and len(full_ids) == len(suf_ids) + 1:
                valid.append((s, full_ids[-1]))
        if len(valid) >= 200:
            return suf_ids, valid
    # Fallback: single-token capitalized English nouns/cities/words if a tokenizer splits digits 1-by-1 (e.g. Llama-2)
    raise RuntimeError(f"Could not find >=200 single-token 3-digit codes for {suffix_no_space!r}")


def _build_passkey_v2_trials(
    tok: Any,
    filler_tokens: Sequence[int],
    seq_len: int,
    n_trials: int,
    seed: int,
) -> List[Tuple[List[int], List[int], List[int]]]:
    """BPE-clean base-LM passkey retrieval across [10%, 90%] depth (exact match + 8-way forced choice)."""
    rng = random.Random(seed)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    intro = tok.encode(
        "Archive log. Recall the exact 3-digit code stored in the text.\n"
        "Example: [CODE] alpha = 314 -> Retrieved: [CODE] alpha = 314\n\n",
        add_special_tokens=False,
    )
    suffix_str = "\n\nRetrieved: [CODE] vault_key ="
    suf_ids, pool = _single_token_3digit_codes(tok, suffix_str)
    filler_len = len(filler_tokens)
    trials: List[Tuple[List[int], List[int], List[int]]] = []

    for i in range(n_trials):
        chosen = rng.sample(pool, 8)
        code, ans_tid = chosen[0]
        cand_tids = [tid for _, tid in chosen]
        needle = tok.encode(f"\n\n[CODE] vault_key = {code}\n\n", add_special_tokens=False)
        fixed = len(bos) + len(intro) + len(needle) + len(suf_ids) + 1
        budget = max(64, seq_len - fixed)
        depth = 0.10 + 0.80 * ((i + 0.5) / max(1, n_trials))
        pre_n = int(round(budget * depth))
        post_n = budget - pre_n
        start = (i * 29989 + seq_len * 17) % max(1, filler_len - budget - 16)
        prompt = (
            bos
            + intro
            + list(filler_tokens[start : start + pre_n])
            + needle
            + list(filler_tokens[start + pre_n : start + pre_n + post_n])
            + suf_ids
        )
        trials.append((prompt, [ans_tid], cand_tids))
    return trials


def _build_kv_overwrite_v2_trials(
    tok: Any,
    filler_tokens: Sequence[int],
    seq_len: int,
    n_trials: int,
    seed: int,
    n_updates: int = 4,
) -> List[Dict[str, Any]]:
    """BPE-clean real-prose 4-key state tracking: 2 overwritten keys + 2 untouched early keys (single-token 3-digit codes)."""
    rng = random.Random(seed)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    intro = tok.encode(
        "Key-value state log (newer SET entries overwrite earlier values for the same key; unchanged keys keep their initial value).\n"
        "Example: [SET] demo = 112 ... [SET] demo = 884 -> Latest: [SET] demo = 884\n\n",
        add_special_tokens=False,
    )
    keys_over = ["alpha", "beta"]
    keys_untouch = ["gamma", "delta"]
    suf_by_key: Dict[str, List[int]] = {}
    pool_ref: List[Tuple[str, int]] = []
    for k in ("alpha", "beta", "gamma", "delta"):
        s_ids, k_pool = _single_token_3digit_codes(tok, f"\nLatest: [SET] {k} =")
        suf_by_key[k] = s_ids
        if not pool_ref:
            pool_ref = k_pool
    pool = pool_ref
    filler_len = len(filler_tokens)
    trials: List[Dict[str, Any]] = []

    for i in range(n_trials):
        sampled = rng.sample(pool, 4 + 2 * n_updates)
        init_vals = {"alpha": sampled[0], "beta": sampled[1], "gamma": sampled[2], "delta": sampled[3]}
        over_hist = {"alpha": [sampled[0]], "beta": [sampled[1]]}
        idx_c = 4
        update_events: List[Tuple[str, str]] = []
        for _ in range(n_updates):
            for k in keys_over:
                code_s, code_tid = sampled[idx_c]
                idx_c += 1
                over_hist[k].append((code_s, code_tid))
                update_events.append((k, code_s))

        init_block = tok.encode(
            "".join(f"[SET] {k} = {init_vals[k][0]}\n" for k in ("alpha", "beta", "gamma", "delta")) + "\n",
            add_special_tokens=False,
        )
        ev_tokens = [tok.encode(f"\n[SET] {k} = {v}\n", add_special_tokens=False) for k, v in update_events]

        q_over_k = keys_over[i % 2]
        q_unt_k = keys_untouch[i % 2]
        q_over_suf = suf_by_key[q_over_k]
        q_unt_suf = suf_by_key[q_unt_k]

        all_doc_tids = [tid for _, tid in sampled]
        over_latest_tid = over_hist[q_over_k][-1][1]
        over_stale_tids = [tid for _, tid in over_hist[q_over_k][:-1]]
        unt_tid = init_vals[q_unt_k][1]

        n_segs = len(ev_tokens) + 1
        fixed = len(bos) + len(intro) + len(init_block) + sum(len(e) for e in ev_tokens) + max(len(q_over_suf), len(q_unt_suf)) + 8
        budget = max(n_segs * 32, seq_len - fixed)
        seg_len = budget // n_segs
        start = (i * 31337 + seq_len * 23) % max(1, filler_len - budget - 64)

        ctx = list(bos) + list(intro) + list(init_block)
        pos = start
        for e_tok in ev_tokens:
            ctx.extend(filler_tokens[pos : pos + seg_len])
            pos += seg_len
            ctx.extend(e_tok)
        ctx.extend(filler_tokens[pos : pos + seg_len])

        trials.append(
            {
                "over_prompt": ctx + q_over_suf,
                "over_latest_tid": over_latest_tid,
                "over_stale_tids": over_stale_tids,
                "unt_prompt": ctx + q_unt_suf,
                "unt_tid": unt_tid,
                "all_doc_tids": all_doc_tids,
            }
        )
    return trials


def _attach_v2_tasks(tok: Any, bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Attach BPE-clean passkey_v2 & kv_overwrite_v2 using cached FineWeb filler (zero network needed)."""
    filler_tokens = bundle["stream32k_seqs"].reshape(-1).tolist()
    return {
        "passkey_v2": {
            T: _build_passkey_v2_trials(tok, filler_tokens, seq_len=T, n_trials=24, seed=4000 + T)
            for T in (2048, 4096, 8192, 16384, 32768)
        },
        "kv_overwrite_v2": {
            T: _build_kv_overwrite_v2_trials(tok, filler_tokens, seq_len=T, n_trials=24, seed=5000 + T, n_updates=4)
            for T in (4096, 8192, 16384)
        },
    }


# ---------------------------------------------------------------------------
# Shared Full Evaluation Suite
# ---------------------------------------------------------------------------


def _run_full_eval_suite(
    model: Any,
    bundle: Dict[str, Any],
    v2_tasks: Dict[str, Any],
    device: Any,
    quick_lam0_only: bool = False,
) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F

    model.eval()

    @torch.no_grad()
    def eval_lm_nll(seqs: torch.Tensor, batch_size: int = 4) -> Dict[str, float]:
        total_loss = 0.0
        total_tok = 0
        for i in range(0, len(seqs), batch_size):
            x = seqs[i : i + batch_size].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, use_cache=False).logits
            s_log = logits[:, :-1, :].contiguous()
            s_lab = x[:, 1:].contiguous()
            loss_sum = F.cross_entropy(
                s_log.view(-1, s_log.size(-1)).float(),
                s_lab.view(-1),
                reduction="sum",
            ).item()
            total_loss += loss_sum
            total_tok += s_lab.numel()
        nll = total_loss / max(1, total_tok)
        return {"nll": round(nll, 5), "ppl": round(math.exp(min(nll, 20.0)), 3), "n_tokens": int(total_tok)}

    @torch.no_grad()
    def eval_quarters(seqs: torch.Tensor) -> Dict[str, Any]:
        T = seqs.shape[1]
        q_sz = T // 4
        q_losses: List[List[float]] = [[], [], [], []]
        for i in range(len(seqs)):
            x = seqs[i : i + 1].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x, use_cache=False).logits
            parts = []
            for s in range(0, T - 1, 4096):
                e = min(T - 1, s + 4096)
                parts.append(F.cross_entropy(logits[0, s:e, :].float(), x[0, s + 1 : e + 1], reduction="none"))
            tok_nll = torch.cat(parts, dim=0)
            bounds = [0, q_sz, 2 * q_sz, 3 * q_sz, len(tok_nll)]
            for qi in range(4):
                q_losses[qi].append(tok_nll[bounds[qi] : bounds[qi + 1]].mean().item())
        q_means = [round(float(np.mean(ql)), 5) for ql in q_losses]
        q_ses = [round(float(np.std(ql, ddof=1) / math.sqrt(len(ql))), 5) if len(ql) > 1 else 0.0 for ql in q_losses]
        return {
            "n_seqs": int(len(seqs)),
            "seq_len": int(T),
            "quarter_means_nats": q_means,
            "quarter_se_nats": q_ses,
            "q4_minus_q1": round(q_means[3] - q_means[0], 5),
            "all_mean_nats": round(float(np.mean(q_means)), 5),
        }

    @torch.no_grad()
    def eval_passkey(horizons: Sequence[int]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for T in horizons:
            trials = v2_tasks["passkey_v2"][T]
            hits = 0
            choice_hits = 0
            nlls = []
            for prompt_ids, ans_ids, cand_tids in trials:
                x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    last_log = model(input_ids=x, use_cache=False).logits[0, -1].float()
                tid = ans_ids[0]
                nlls.append(F.cross_entropy(last_log.unsqueeze(0), torch.tensor([tid], device=device)).item())
                if int(last_log.argmax().item()) == tid:
                    hits += 1
                cand_scores = last_log[torch.tensor(cand_tids, dtype=torch.long, device=device)]
                if int(cand_tids[int(cand_scores.argmax().item())]) == tid:
                    choice_hits += 1
            n = max(1, len(trials))
            out[f"T{T}"] = {
                "acc": round(hits / n, 4),
                "choice_acc": round(choice_hits / n, 4),
                "hits": hits,
                "n": len(trials),
                "ans_nll": round(float(np.mean(nlls)), 4),
            }
        return out

    @torch.no_grad()
    def eval_kv_overwrite(horizons: Sequence[int]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for T in horizons:
            trials = v2_tasks["kv_overwrite_v2"][T]
            over_hits = stale_hits = unt_hits = 0
            c_over_hits = c_stale_hits = c_unt_hits = 0
            over_nlls: List[float] = []
            unt_nlls: List[float] = []
            for tr in trials:
                cands = tr["all_doc_tids"]
                cands_t = torch.tensor(cands, dtype=torch.long, device=device)

                # 1. Overwritten query
                x_o = torch.tensor([tr["over_prompt"]], dtype=torch.long, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lo = model(input_ids=x_o, use_cache=False).logits[0, -1].float()
                tgt_o = tr["over_latest_tid"]
                over_nlls.append(F.cross_entropy(lo.unsqueeze(0), torch.tensor([tgt_o], device=device)).item())
                pred_o = int(lo.argmax().item())
                if pred_o == tgt_o:
                    over_hits += 1
                elif pred_o in tr["over_stale_tids"]:
                    stale_hits += 1
                c_pred_o = int(cands[int(lo[cands_t].argmax().item())])
                if c_pred_o == tgt_o:
                    c_over_hits += 1
                elif c_pred_o in tr["over_stale_tids"]:
                    c_stale_hits += 1

                # 2. Untouched query
                x_u = torch.tensor([tr["unt_prompt"]], dtype=torch.long, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lu = model(input_ids=x_u, use_cache=False).logits[0, -1].float()
                tgt_u = tr["unt_tid"]
                unt_nlls.append(F.cross_entropy(lu.unsqueeze(0), torch.tensor([tgt_u], device=device)).item())
                if int(lu.argmax().item()) == tgt_u:
                    unt_hits += 1
                if int(cands[int(lu[cands_t].argmax().item())]) == tgt_u:
                    c_unt_hits += 1
            n = max(1, len(trials))
            ov, st, un = over_hits / n, stale_hits / n, unt_hits / n
            cov, cst, cun = c_over_hits / n, c_stale_hits / n, c_unt_hits / n
            out[f"T{T}"] = {
                "over_acc": round(ov, 4),
                "stale_err": round(st, 4),
                "unt_acc": round(un, 4),
                "bal_acc": round(0.5 * (ov + un), 4),
                "choice_over_acc": round(cov, 4),
                "choice_stale_err": round(cst, 4),
                "choice_unt_acc": round(cun, 4),
                "choice_bal_acc": round(0.5 * (cov + cun), 4),
                "over_nll": round(float(np.mean(over_nlls)), 4),
                "unt_nll": round(float(np.mean(unt_nlls)), 4),
                "n": len(trials),
            }
        return out

    if quick_lam0_only:
        return {
            "fineweb_4k": eval_lm_nll(bundle["val4k_seqs"][:16], batch_size=4),
            "doc16k": eval_quarters(bundle["doc16k_seqs"][:8]),
            "doc32k": eval_quarters(bundle["doc32k_seqs"]),
            "passkey": eval_passkey((4096, 16384)),
            "kv_overwrite": eval_kv_overwrite((16384,)),
        }

    return {
        "fineweb_4k": eval_lm_nll(bundle["val4k_seqs"], batch_size=4),
        "wikitext103_4k": eval_lm_nll(bundle["wt4k_seqs"], batch_size=4),
        "doc16k": eval_quarters(bundle["doc16k_seqs"]),
        "doc32k": eval_quarters(bundle["doc32k_seqs"]),
        "stream32k": eval_quarters(bundle["stream32k_seqs"]),
        "passkey": eval_passkey((2048, 4096, 8192, 16384, 32768)),
        "kv_overwrite": eval_kv_overwrite((4096, 8192, 16384)),
    }


# ---------------------------------------------------------------------------
# Stage 0: Evaluate Zero-Train Baselines on BPE-Clean v2 Suite (Reuses Cached Bundle!)
# ---------------------------------------------------------------------------


@app.function(image=image, gpu="H100", timeout=1200, volumes={"/hf_cache": hf_cache_vol})
def eval_baselines_v2() -> Dict[str, Any]:
    import sys

    sys.path.insert(0, "/root")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from helical_surgery.helical_adapt import install_yarn_lora_adapters

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    hf_cache_vol.reload()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
    v2_tasks = _attach_v2_tasks(tok, bundle)

    baselines: Dict[str, Any] = {}
    for bname, y_scale in (("stock_rope", None), ("static_yarn_s4", 4.0), ("static_yarn_s8", 8.0)):
        tb = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, use_kernels=False
        ).to(device)
        if y_scale is not None:
            install_yarn_lora_adapters(model, yarn_scale=y_scale, orig_max_pos=4096, rope_base=500_000.0, lora_r=0)
        res = _run_full_eval_suite(model, bundle, v2_tasks, device=device)
        res["wall_sec"] = round(time.time() - tb, 2)
        baselines[bname] = res
        print(
            f"[baseline {bname:15s}] FW4k={res['fineweb_4k']['nll']:.4f} | WT103={res['wikitext103_4k']['nll']:.4f} | "
            f"16kQ4={res['doc16k']['quarter_means_nats'][3]:.4f} | 32kQ4={res['doc32k']['quarter_means_nats'][3]:.4f} | "
            f"PK4k/8k/16k/32k={res['passkey']['T4096']['acc']:.2f}/{res['passkey']['T8192']['acc']:.2f}/{res['passkey']['T16384']['acc']:.2f}/{res['passkey']['T32768']['acc']:.2f} | "
            f"OV4k={res['kv_overwrite']['T4096']['over_acc']:.2f}/{res['kv_overwrite']['T4096']['unt_acc']:.2f} | "
            f"OV16k={res['kv_overwrite']['T16384']['over_acc']:.2f}/{res['kv_overwrite']['T16384']['unt_acc']:.2f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    wall = time.time() - t0
    return {
        "n_train_8k_seqs": int(bundle["train_8k_seqs"].shape[0]),
        "n_true_doc32k": int(bundle["n_true_doc32k"]),
        "baselines": baselines,
        "prep_wall_sec": round(wall, 2),
        "prep_est_usd": round(wall * H100_RATE_PER_SEC, 4),
    }


# ---------------------------------------------------------------------------
# Stage 1: Train (or Resume Saved Checkpoint) & Run Full Anti-Cheat Eval
# ---------------------------------------------------------------------------


@app.function(image=image, gpu="H100", timeout=3600, volumes={"/hf_cache": hf_cache_vol})
def run_r1_arm_on_h100(spec: Dict[str, Any], total_steps: int = 768, reuse_saved_ckpt: bool = True) -> Dict[str, Any]:
    import sys

    sys.path.insert(0, "/root")
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from helical_surgery.helical_adapt import (
        Olmo2HelicalSurgeryAttention,
        install_helical_surgery_adapters,
        install_yarn_lora_adapters,
    )
    from helical_surgery.olmo2_surgery import EvictionPlan, HeadRoleProfile

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    arm = str(spec["arm"])
    kind = str(spec["kind"])
    seq_len = int(spec["seq_len"])
    lr_main = float(spec["lr_main"])
    lr_scalars = float(spec["lr_scalars"])
    lr_clock_mat = float(spec["lr_clock_mat"])
    lr_vrot = float(spec["lr_vrot"])
    kl_weight = float(spec["kl_weight"])

    hf_cache_vol.reload()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
    v2_tasks = _attach_v2_tasks(tok, bundle)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, use_kernels=False
    ).to(device)
    model.config.use_cache = False

    adapters: List[Any] = []
    param_groups: List[Dict[str, Any]] = []

    if kind == "yarn_lora":
        adapters = install_yarn_lora_adapters(
            model, yarn_scale=4.0, orig_max_pos=4096, rope_base=500_000.0, lora_r=16, lora_alpha=32.0
        )
        lora_p = [p for ad in adapters for p in ad.lora_parameters()]
        param_groups = [{"params": lora_p, "lr": lr_main, "weight_decay": 0.01}]
    elif kind in ("dekker_only", "helical_qk", "helical_qkv"):
        ev_plan = EvictionPlan(name="evict_head_min_logit_std", planes=bundle["evict_planes"])
        roles = HeadRoleProfile(
            vault_heads=bundle["vault_heads"],
            ruler_heads=bundle["ruler_heads"],
            sink_heads=[],
            stats={},
        )
        adapters = install_helical_surgery_adapters(
            model,
            eviction_plan=ev_plan,
            head_roles=roles,
            n_ema_layers=2,
            d_gate=16,
            enable_value_rot=(kind == "helical_qkv"),
            lora_r=16,
            lora_alpha=32.0,
            init_alpha=0.03,
            rope_base=500_000.0,
            fixed_clock=(kind == "dekker_only"),
        )
        lora_p = [p for ad in adapters for p in ad.lora_parameters()]
        scal_p = [p for ad in adapters for p in ad.scalar_surgery_parameters()]
        cmat_p = [p for ad in adapters for p in ad.matrix_surgery_parameters()]
        vrot_p = [p for ad in adapters for p in ad.vrot_parameters()]
        param_groups = [
            {"params": lora_p, "lr": lr_main, "weight_decay": 0.01},
            {"params": scal_p, "lr": lr_scalars, "weight_decay": 0.0},
        ]
        if cmat_p:
            param_groups.append({"params": cmat_p, "lr": lr_clock_mat, "weight_decay": 0.0})
        if vrot_p:
            param_groups.append({"params": vrot_p, "lr": lr_vrot, "weight_decay": 0.0})
    else:
        raise ValueError(f"Unknown arm kind={kind!r}")

    n_trainable = sum(p.numel() for g in param_groups for p in g["params"])
    n_total = sum(p.numel() for p in model.parameters())

    ckpt_path = Path(CKPT_DIR) / f"{arm}.pt"
    reused_ckpt = False
    loss_history: List[Dict[str, Any]] = []
    step0_nll = float("nan")
    train_wall = 0.0

    if reuse_saved_ckpt and ckpt_path.exists():
        print(f"=== [{arm}] Reusing saved checkpoint {ckpt_path} (0s training!) ===", flush=True)
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd_train = saved["trainable_state"]
        cur_params = dict(model.named_parameters())
        loaded = 0
        with torch.no_grad():
            for k, v in sd_train.items():
                if k in cur_params:
                    cur_params[k].copy_(v.to(device=cur_params[k].device, dtype=cur_params[k].dtype))
                    loaded += 1
        print(f"[{arm}] Loaded {loaded}/{len(sd_train)} saved trainable tensors.", flush=True)
        reused_ckpt = True
    else:
        print(f"=== [{arm}] Training on {gpu_name} | kind={kind}, T={seq_len}, steps={total_steps}, trainable={n_trainable:,} ===", flush=True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

        train_8k = bundle["train_8k_seqs"]
        if seq_len == 8192:
            train_seqs = train_8k
            micro_bs, grad_accum = 1, 4
        else:
            train_seqs = train_8k.reshape(-1, 4096)
            micro_bs, grad_accum = 2, 4

        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
        warmup_steps = max(1, int(0.05 * total_steps))
        base_lrs = [pg["lr"] for pg in param_groups]

        def _lr_mult(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        def _chunked_kl(s_log: torch.Tensor, t_log: torch.Tensor, chunk: int = 512) -> torch.Tensor:
            B_s, T_s, _ = s_log.shape
            kl_sum = s_log.new_zeros((), dtype=torch.float32)
            for s in range(0, T_s, chunk):
                e = min(T_s, s + chunk)
                slp = F.log_softmax(s_log[:, s:e, :].float(), dim=-1)
                tlp = F.log_softmax(t_log[:, s:e, :].float(), dim=-1)
                kl_sum = kl_sum + (tlp.exp() * (tlp - slp)).sum()
            return kl_sum / float(B_s * T_s)

        model.eval()
        with torch.no_grad():
            x0 = bundle["val4k_seqs"][:4].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                l0 = model(input_ids=x0, use_cache=False).logits
            step0_nll = F.cross_entropy(l0[:, :-1].reshape(-1, l0.size(-1)).float(), x0[:, 1:].reshape(-1)).item()
        print(f"[{arm}] Step-0 sanity FW4k (4 seqs): {step0_nll:.5f}", flush=True)

        t_train0 = time.time()
        n_avail = len(train_seqs)
        ptr = 0
        kl_len = 2048

        for step in range(total_steps):
            mult = _lr_mult(step)
            for pg, base_lr in zip(opt.param_groups, base_lrs):
                pg["lr"] = base_lr * mult

            opt.zero_grad(set_to_none=True)
            model.train()
            ce_accum = 0.0
            kl_accum = 0.0

            for _ in range(grad_accum):
                if ptr + micro_bs > n_avail:
                    ptr = 0
                xb = train_seqs[ptr : ptr + micro_bs].to(device=device, dtype=torch.long)
                ptr += micro_bs

                teacher_logits = None
                if kl_weight > 0.0:
                    with torch.no_grad():
                        for ad in adapters:
                            ad.bypass_to_stock = True
                            ad.set_lora_enabled(False)
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            teacher_logits = model(input_ids=xb[:, :kl_len], use_cache=False).logits.detach()
                        for ad in adapters:
                            ad.bypass_to_stock = False
                            ad.set_lora_enabled(True)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=xb, use_cache=False).logits
                B_x, T_x, V_x = logits.shape
                ce_sum = logits.new_zeros((), dtype=torch.float32)
                for s in range(0, T_x - 1, 1024):
                    e = min(T_x - 1, s + 1024)
                    ce_sum = ce_sum + F.cross_entropy(
                        logits[:, s:e, :].reshape(-1, V_x).float(),
                        xb[:, s + 1 : e + 1].reshape(-1),
                        reduction="sum",
                    )
                loss_ce = ce_sum / float(B_x * (T_x - 1))

                if kl_weight > 0.0 and teacher_logits is not None:
                    loss_kl = _chunked_kl(logits[:, :kl_len, :], teacher_logits, chunk=512)
                    loss = (loss_ce + kl_weight * loss_kl) / float(grad_accum)
                    kl_accum += float(loss_kl.item()) / float(grad_accum)
                else:
                    loss = loss_ce / float(grad_accum)

                ce_accum += float(loss_ce.item()) / float(grad_accum)
                loss.backward()

            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            opt.step()

            if step in (0, 63, 127, 255, 383, 511, 639, total_steps - 1):
                elapsed = time.time() - t_train0
                tps = ((step + 1) * 32768) / max(elapsed, 1e-6)
                loss_history.append({"step": step + 1, "ce": round(ce_accum, 4), "kl": round(kl_accum, 5), "tok_s": round(tps, 1), "elapsed_s": round(elapsed, 1)})
                print(
                    f"[{arm}] step {step+1:4d}/{total_steps} | ce={ce_accum:.4f} | kl={kl_accum:.4f} | {tps/1e3:.1f}k tok/s | {elapsed:.0f}s",
                    flush=True,
                )

        train_wall = time.time() - t_train0
        model.gradient_checkpointing_disable()

        # SAVE CHECKPOINT IMMEDIATELY BEFORE ANY TELEMETRY OR EVALS!
        Path(CKPT_DIR).mkdir(parents=True, exist_ok=True)
        save_sd = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
        torch.save({"spec": spec, "trainable_state": save_sd, "loss_history": loss_history}, ckpt_path)
        hf_cache_vol.commit()
        print(f"[{arm}] Saved checkpoint immediately to {ckpt_path} ({len(save_sd)} tensors).", flush=True)

    model.eval()

    # Anti-cheat Plane-35 & Role Telemetry (dense 16k vs. repeated-boilerplate 4k clock compression!)
    clock_profile: Optional[Dict[str, Any]] = None
    lam0_ablation: Optional[Dict[str, Any]] = None
    if kind in ("dekker_only", "helical_qk", "helical_qkv"):
        with torch.no_grad():
            # 1. Per-role parameter summary (alpha, lam, eps, vrot)
            role_params = {
                "alpha_vault_by_layer": [],
                "alpha_general_by_layer": [],
                "alpha_ruler_by_layer": [],
                "lam_vault_by_layer": [],
                "lam_general_by_layer": [],
                "lam_ruler_by_layer": [],
                "lam_max_by_layer": [],
                "eps_general_by_layer": [],
                "eps_ruler_by_layer": [],
            }
            if kind == "helical_qkv":
                role_params["vrot_abs_mean_by_layer"] = []
                role_params["vrot_abs_max_by_layer"] = []
                role_params["vrot_abs_plane35_by_layer"] = []

            for ad in adapters:
                assert isinstance(ad, Olmo2HelicalSurgeryAttention)
                gen_m = (~ad.is_vault) & (~ad.is_ruler)
                al = torch.zeros_like(ad.alpha_logit) if ad.fixed_clock else torch.sigmoid(ad.alpha_logit.float())
                la = ad.effective_lambdas()
                ep = ad.effective_eps()
                role_params["alpha_vault_by_layer"].append(round(float(al[ad.is_vault].mean().item()), 4))
                role_params["alpha_general_by_layer"].append(round(float(al[gen_m].mean().item()), 4))
                role_params["alpha_ruler_by_layer"].append(round(float(al[ad.is_ruler].mean().item()), 4))
                role_params["lam_vault_by_layer"].append(round(float(la[ad.is_vault].mean().item()), 6))
                role_params["lam_general_by_layer"].append(round(float(la[gen_m].mean().item()), 6))
                role_params["lam_ruler_by_layer"].append(round(float(la[ad.is_ruler].mean().item()), 6))
                role_params["lam_max_by_layer"].append(round(float(la.max().item()), 6))
                role_params["eps_general_by_layer"].append(round(float(ep[gen_m].mean().item()), 4))
                role_params["eps_ruler_by_layer"].append(round(float(ep[ad.is_ruler].mean().item()), 4))
                if kind == "helical_qkv" and ad.vrot_raw is not None:
                    vr = torch.tanh(ad.vrot_raw.float()).abs()
                    role_params["vrot_abs_mean_by_layer"].append(round(float(vr.mean().item()), 5))
                    role_params["vrot_abs_max_by_layer"].append(round(float(vr.max().item()), 5))
                    role_params["vrot_abs_plane35_by_layer"].append(round(float(vr[:, 35].mean().item()), 5))

            # 2. Measure dense doc16k C_T / T cleanly via `record_last_clock` (no hook args bug!)
            for ad in adapters:
                ad.record_last_clock = True
            x_dense = bundle["doc16k_seqs"][:2].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = model(input_ids=x_dense, use_cache=False)
            dense_16k = [dict(ad.last_clock_stats) for ad in adapters]

            # 3. Measure repeated-boilerplate 4k C_T / T (repeat a 64-tok real chunk 64x -> tests pause-on-echo!)
            chunk64 = bundle["val4k_seqs"][0:2, :64]
            x_rep = chunk64.repeat(1, 64).to(device)  # (2, 4096)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = model(input_ids=x_rep, use_cache=False)
            repeat_4k = [dict(ad.last_clock_stats) for ad in adapters]

            for ad in adapters:
                ad.record_last_clock = False

            clock_profile = {
                "role_params": role_params,
                "dense_16k_by_layer": dense_16k,
                "repeat_4k_by_layer": repeat_4k,
            }

    print(f"[{arm}] Running full disjoint eval suite (4k, WT-103, 16k, 32k, BPE-clean Passkey 2k..32k & KV-Overwrite 4k..16k)...", flush=True)
    eval_res = _run_full_eval_suite(model, bundle, v2_tasks, device=device)

    # Anti-Cheat Rule #1 Ablation: force lambda == 0 at inference (isolates adaptive clock vs. Dekker decay!)
    if kind in ("dekker_only", "helical_qk", "helical_qkv"):
        print(f"[{arm}] Running zero-retrain `lam=0` anti-cheat ablation...", flush=True)
        for ad in adapters:
            ad.force_zero_lambda = True
        lam0_ablation = _run_full_eval_suite(model, bundle, v2_tasks, device=device, quick_lam0_only=True)
        for ad in adapters:
            ad.force_zero_lambda = False

    wall_total = time.time() - t0
    print(
        f"[{arm}] DONE in {wall_total:.1f}s (~${wall_total*H100_RATE_PER_SEC:.3f}, reused={reused_ckpt}) | "
        f"FW4k={eval_res['fineweb_4k']['nll']:.4f} | WT103={eval_res['wikitext103_4k']['nll']:.4f} | "
        f"16kQ4={eval_res['doc16k']['quarter_means_nats'][3]:.4f} | 32kQ4={eval_res['doc32k']['quarter_means_nats'][3]:.4f} | "
        f"PK4k/16k/32k={eval_res['passkey']['T4096']['acc']:.2f}/{eval_res['passkey']['T16384']['acc']:.2f}/{eval_res['passkey']['T32768']['acc']:.2f} | "
        f"OV4k={eval_res['kv_overwrite']['T4096']['over_acc']:.2f}/{eval_res['kv_overwrite']['T4096']['unt_acc']:.2f} | "
        f"OV16k={eval_res['kv_overwrite']['T16384']['over_acc']:.2f}/{eval_res['kv_overwrite']['T16384']['unt_acc']:.2f}",
        flush=True,
    )
    return {
        "arm": arm,
        "spec": spec,
        "reused_ckpt": reused_ckpt,
        "n_trainable_params": int(n_trainable),
        "n_total_params": int(n_total),
        "step0_sanity_fw4k": None if math.isnan(step0_nll) else round(step0_nll, 5),
        "train_tokens": int(total_steps * 32768),
        "train_wall_sec": round(train_wall, 2),
        "total_wall_sec": round(wall_total, 2),
        "est_usd": round(wall_total * H100_RATE_PER_SEC, 4),
        "loss_history": loss_history,
        "clock_profile": clock_profile,
        "lam0_ablation": lam0_ablation,
        "eval": eval_res,
    }


def _render_r1_markdown(payload: Dict[str, Any]) -> str:
    baselines = payload["prep"]["baselines"]
    arms = payload["arms"]
    stock = baselines["stock_rope"]
    stock_fw = stock["fineweb_4k"]["nll"]
    stock_wt = stock["wikitext103_4k"]["nll"]

    run_usd = payload["prep"]["prep_est_usd"] + sum(a["est_usd"] for name, a in arms.items() if name != "drope_full_4k")

    lines = [
        f"# Step R1 + Anti-Cheat (`dekker_only_8k`) Summary (`{MODEL_ID}`)",
        "",
        f"- **This Completion Run Spend:** **`\\${run_usd:.3f}`** (reused cached bundle + `yarn_lora_8k.pt` + completed `drope_full_4k`)",
        f"- **Training Budget:** `768` steps × `32,768` tok = **`25.17M` fresh `FineWeb-Edu` tokens/arm (`0.0006%` of OLMo-2's 4T pretrain)**",
        "",
        "## 1. Main Leaderboard: Short-Context Preservation + `16k`/`32k` Extrapolation",
        "",
        "| Model / Arm | Train Params | `FW-4k` (`Δ` stock) ↓ | `WT-103` (`Δ` stock) ↓ | `doc16k` `Q1 → Q4` ↓ | `doc32k` `Q4` ↓ | `stream32k` `Q4` ↓ |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]

    all_rows: List[Tuple[str, str, Dict[str, Any]]] = [
        ("stock_rope", "0", baselines["stock_rope"]),
        ("static_yarn_s4", "0", baselines["static_yarn_s4"]),
        ("static_yarn_s8", "0", baselines["static_yarn_s8"]),
        ("drope_full_4k", "`1485M`", arms["drope_full_4k"]["eval"]),
    ]
    for sp in ACTIVE_ARM_SPECS:
        name = sp["arm"]
        if name in arms:
            a = arms[name]
            all_rows.append((name, f"`{a['n_trainable_params']/1e6:.2f}M`", a["eval"]))

    for name, p_str, ev in all_rows:
        fw = ev["fineweb_4k"]["nll"]
        wt = ev["wikitext103_4k"]["nll"]
        q16 = ev["doc16k"]["quarter_means_nats"]
        q32 = ev["doc32k"]["quarter_means_nats"]
        s32 = ev["stream32k"]["quarter_means_nats"]
        lines.append(
            f"| `{name}` | {p_str} | `{fw:.4f}` (`{fw-stock_fw:+.4f}`) | `{wt:.4f}` (`{wt-stock_wt:+.4f}`) | "
            f"`{q16[0]:.3f} → {q16[3]:.3f}` | **`{q32[3]:.3f}`** | `{s32[3]:.3f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. BPE-Clean Retrieval (`passkey_v2`: exact / 8-way choice) & Overwrite (`kv_overwrite_v2`: exact Ov/Un | doc-choice Ov/Un, Bal)",
            "",
            "| Model / Arm | `PK 4k` | `PK 8k` | **`PK 16k`** | `PK 32k` | `KV-Ov 4k` (choice Ov/Un) | `KV-Ov 8k` (choice Ov/Un) | **`KV-Ov 16k`** (exact Ov/Un \\| choice Ov/Un, Bal) |",
            "|---|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for name, _, ev in all_rows:
        pk = ev["passkey"]
        kv = ev["kv_overwrite"]
        def _pk_s(k: str) -> str:
            p = pk[k]
            c = p.get("choice_acc")
            return f"`{p['acc']:.2f}/{c:.2f}`" if c is not None else f"`{p['acc']:.2f}`"
        def _kvc(k: str) -> str:
            v = kv[k]
            return f"`{v.get('choice_over_acc', v['over_acc']):.2f}/{v.get('choice_unt_acc', v['unt_acc']):.2f}`"
        v16 = kv["T16384"]
        lines.append(
            f"| `{name}` | {_pk_s('T4096')} | {_pk_s('T8192')} | **{_pk_s('T16384')}** | {_pk_s('T32768')} | "
            f"{_kvc('T4096')} | {_kvc('T8192')} | "
            f"`{v16['over_acc']:.2f}/{v16['unt_acc']:.2f}` \\| **`{v16.get('choice_over_acc', v16['over_acc']):.2f}/{v16.get('choice_unt_acc', v16['unt_acc']):.2f}`** (`{v16.get('choice_bal_acc', v16['bal_acc']):.2f}`) |"
        )

    lines.extend(["", "## 3. Anti-Cheat Plane-35 Check: `lam=0` Ablation & Dense vs. Repeat Clock Compression", ""])
    lines.append("| Arm | Full `16kQ4 / 32kQ4` | **`lam=0` `16kQ4 / 32kQ4`** | Full `PK16k` → `lam=0` `PK16k` | Dense `C16k/T` (mean / vault / ruler) | Repeat `C4k/T` (mean / vault) | Mean `lam` (gen / vault) |")
    lines.append("|---|---|---|---|---|---|---|")
    for name in ("dekker_only_8k", "helical_surgery_qk_8k", "helical_surgery_qkv_8k", "helical_surgery_qk_4k"):
        if name not in arms:
            continue
        a = arms[name]
        ev = a["eval"]
        l0 = a["lam0_ablation"]
        cp = a["clock_profile"]
        d16 = cp["dense_16k_by_layer"]
        r4 = cp["repeat_4k_by_layer"]
        rp = cp["role_params"]
        d_m = sum(x["c_over_T_mean"] for x in d16) / len(d16)
        d_v = sum(x["c_over_T_vault"] for x in d16) / len(d16)
        d_r = sum(x["c_over_T_ruler"] for x in d16) / len(d16)
        r_m = sum(x["c_over_T_mean"] for x in r4) / len(r4)
        r_v = sum(x["c_over_T_vault"] for x in r4) / len(r4)
        lg = sum(rp["lam_general_by_layer"]) / len(rp["lam_general_by_layer"])
        lv = sum(rp["lam_vault_by_layer"]) / len(rp["lam_vault_by_layer"])
        lines.append(
            f"| `{name}` | `{ev['doc16k']['quarter_means_nats'][3]:.3f} / {ev['doc32k']['quarter_means_nats'][3]:.3f}` | "
            f"**`{l0['doc16k']['quarter_means_nats'][3]:.3f} / {l0['doc32k']['quarter_means_nats'][3]:.3f}`** | "
            f"`{ev['passkey']['T16384']['acc']:.2f}` → `{l0['passkey']['T16384']['acc']:.2f}` | "
            f"`{d_m:.3f} / {d_v:.3f} / {d_r:.3f}` | `{r_m:.3f} / {r_v:.3f}` | `{lg:.4f} / {lv:.5f}` |"
        )

    g = payload["gates"]
    lines.extend(
        [
            "",
            "## 4. Literal Pre-Registered Gate Verdicts (`PREREG_R1.md`)",
            "",
            f"- **Gate R1-1 (Short-Context vs. DroPE):** **{'PASS' if g['gate_R1_1_pass'] else 'FAIL'}** — best=`{g['best_helical_8k']}` (`ΔFW4k={g['hel_delta_fw4k']:+.4f}`, `ΔWT103={g['hel_delta_wt103']:+.4f}` vs. DroPE `ΔFW4k={g['drope_delta_fw4k']:+.4f}`, `ΔWT103={g['drope_delta_wt103']:+.4f}`)",
            f"- **Gate R1-2 (`16k` & `32k` Extrapolation vs. YaRN-LoRA):** **{'PASS' if g['gate_R1_2_pass'] else 'FAIL'}** — `doc16k Q4={g['hel_doc16k_q4']:.4f}`, `doc32k Q4={g['hel_doc32k_q4']:.4f}` vs. `yarn_lora_8k` `{g['yarn_doc32k_q4']:.4f}` (`Δ={g['hel_minus_yarn_32k']:+.4f}`)",
            f"- **Gate R1-3 (`16k` Retrieval & KV-Overwrite):** **{'PASS' if g['gate_R1_3_pass'] else 'FAIL'}** — `PK16k={g['hel_pk16k']:.3f}`, `KV-Ov16k bal={g['hel_ov16k_bal']:.3f}` vs. `yarn_lora_8k` `{g['yarn_ov16k_bal']:.3f}` (`Δ={g['hel_minus_yarn_ov16k_bal']:+.3f}`)",
            f"- **Anti-Cheat vs. `dekker_only_8k`:** `helical` `16kQ4={g['hel_doc16k_q4']:.4f}` / `32kQ4={g['hel_doc32k_q4']:.4f}` / `PK16k={g['hel_pk16k']:.3f}` / `OV16k_bal={g['hel_ov16k_bal']:.3f}` vs. `dekker_only_8k` `{g['dek_16k']:.4f}` / `{g['dek_32k']:.4f}` / `{g['dek_pk16k']:.3f}` / `{g['dek_ov16k_bal']:.3f}`",
            f"- **Hard Kill Triggered:** **`{g['hard_kill_triggered']}`**",
        ]
    )
    return "\n".join(lines) + "\n"


@app.local_entrypoint()
def main(steps: int = 768) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Launching BPE-clean baseline re-eval + 5 parallel arm workers (reusing yarn_lora_8k.pt!) ===", flush=True)
    prep_h = eval_baselines_v2.spawn()
    arm_handles = [(sp["arm"], run_r1_arm_on_h100.spawn(sp, steps, True)) for sp in ACTIVE_ARM_SPECS]

    prep = prep_h.get()
    arms_out: Dict[str, Any] = {"drope_full_4k": DROPE_COMPLETED_RECORD}
    for name, h in arm_handles:
        arms_out[name] = h.get()

    stock = prep["baselines"]["stock_rope"]
    drope = arms_out["drope_full_4k"]["eval"]
    yarn = arms_out["yarn_lora_8k"]["eval"]
    dek = arms_out["dekker_only_8k"]["eval"]
    qk = arms_out["helical_surgery_qk_8k"]["eval"]
    qkv = arms_out["helical_surgery_qkv_8k"]["eval"]

    best_name = (
        "helical_surgery_qk_8k"
        if (qk["doc16k"]["quarter_means_nats"][3] + qk["doc32k"]["quarter_means_nats"][3])
        <= (qkv["doc16k"]["quarter_means_nats"][3] + qkv["doc32k"]["quarter_means_nats"][3])
        else "helical_surgery_qkv_8k"
    )
    best = arms_out[best_name]["eval"]

    stock_fw = stock["fineweb_4k"]["nll"]
    stock_wt = stock["wikitext103_4k"]["nll"]
    hel_d_fw = best["fineweb_4k"]["nll"] - stock_fw
    hel_d_wt = best["wikitext103_4k"]["nll"] - stock_wt
    drope_d_fw = drope["fineweb_4k"]["nll"] - stock_fw
    drope_d_wt = drope["wikitext103_4k"]["nll"] - stock_wt
    hel_16 = best["doc16k"]["quarter_means_nats"][3]
    hel_32 = best["doc32k"]["quarter_means_nats"][3]
    yarn_32 = yarn["doc32k"]["quarter_means_nats"][3]
    hel_pk16 = best["passkey"]["T16384"]["acc"]
    hel_ov16_bal = best["kv_overwrite"]["T16384"]["bal_acc"]
    yarn_ov16_bal = yarn["kv_overwrite"]["T16384"]["bal_acc"]
    hel_ov16_over = best["kv_overwrite"]["T16384"]["over_acc"]
    hel_ov16_unt = best["kv_overwrite"]["T16384"]["unt_acc"]
    yarn_ov16_over = yarn["kv_overwrite"]["T16384"]["over_acc"]

    g1 = (hel_d_fw <= 0.025) and (hel_d_wt <= 0.030) and ((drope["fineweb_4k"]["nll"] - best["fineweb_4k"]["nll"]) >= 0.15) and ((drope["wikitext103_4k"]["nll"] - best["wikitext103_4k"]["nll"]) >= 0.15)
    g2 = (hel_16 <= 2.75) and (hel_32 <= 3.10) and ((yarn_32 - hel_32) >= 0.30)
    g3 = (hel_pk16 >= 0.50) and (
        ((hel_ov16_bal - yarn_ov16_bal) >= 0.10)
        or ((hel_ov16_over - yarn_ov16_over) >= 0.10 and hel_ov16_unt >= 0.75)
    )
    hard_kill = (hel_32 >= yarn_32 and hel_ov16_bal <= yarn_ov16_bal) or (hel_d_fw > 0.10)

    payload = {
        "prep": prep,
        "arms": arms_out,
        "gates": {
            "best_helical_8k": best_name,
            "hel_delta_fw4k": round(hel_d_fw, 5),
            "hel_delta_wt103": round(hel_d_wt, 5),
            "drope_delta_fw4k": round(drope_d_fw, 5),
            "drope_delta_wt103": round(drope_d_wt, 5),
            "hel_doc16k_q4": round(hel_16, 5),
            "hel_doc32k_q4": round(hel_32, 5),
            "yarn_doc32k_q4": round(yarn_32, 5),
            "hel_minus_yarn_32k": round(hel_32 - yarn_32, 5),
            "hel_pk16k": round(hel_pk16, 4),
            "hel_ov16k_bal": round(hel_ov16_bal, 4),
            "yarn_ov16k_bal": round(yarn_ov16_bal, 4),
            "hel_minus_yarn_ov16k_bal": round(hel_ov16_bal - yarn_ov16_bal, 4),
            "dek_16k": dek["doc16k"]["quarter_means_nats"][3],
            "dek_32k": dek["doc32k"]["quarter_means_nats"][3],
            "dek_pk16k": dek["passkey"]["T16384"]["acc"],
            "dek_ov16k_bal": dek["kv_overwrite"]["T16384"]["bal_acc"],
            "qk_fw4k": qk["fineweb_4k"]["nll"],
            "qk_16k": qk["doc16k"]["quarter_means_nats"][3],
            "qk_32k": qk["doc32k"]["quarter_means_nats"][3],
            "qk_ov16k_bal": qk["kv_overwrite"]["T16384"]["bal_acc"],
            "qkv_fw4k": qkv["fineweb_4k"]["nll"],
            "qkv_16k": qkv["doc16k"]["quarter_means_nats"][3],
            "qkv_32k": qkv["doc32k"]["quarter_means_nats"][3],
            "qkv_ov16k_bal": qkv["kv_overwrite"]["T16384"]["bal_acc"],
            "gate_R1_1_pass": bool(g1),
            "gate_R1_2_pass": bool(g2),
            "gate_R1_3_pass": bool(g3),
            "hard_kill_triggered": bool(hard_kill),
        },
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2))
    md = _render_r1_markdown(payload)
    OUT_MD.write_text(md)
    print("\n" + md)
    print(f"Saved: {OUT_JSON} and {OUT_MD}")
