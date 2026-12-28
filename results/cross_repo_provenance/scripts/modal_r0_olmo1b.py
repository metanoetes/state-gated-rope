"""Turnkey Modal H100 Runner for Step R0: Zero-Shock RoPE-to-Helical Surgery Diagnostic.

Profiles `allenai/OLMo-2-0425-1B` (`16L, 16H, d_head=128, T_train=4096, rope_theta=500k`) on
strictly disjoint FineWeb-Edu calibration vs. evaluation splits, WikiText-103 test, 16k single-doc
extrapolation, and zero-shot Passkey retrieval (`2k, 4k, 8k, 16k`).

Usage:
  MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \
    /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_r0_olmo1b.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import modal

REPO_DIR = Path(__file__).resolve().parent
RESULTS_DIR = REPO_DIR / "results"
OUT_JSON = RESULTS_DIR / "r0_olmo1b_diagnostic.json"
OUT_MD = RESULTS_DIR / "SUMMARY_R0_OLMO1B.md"
H100_RATE_PER_SEC = 4.29 / 3600.0
MODEL_ID = "allenai/OLMo-2-0425-1B"

app = modal.App("helical-surgery-r0-olmo1b")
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
    .env({"HF_HOME": "/hf_cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("helical_surgery", remote_path="/root/helical_surgery")
)


def _build_passkey_trials(
    tok: Any,
    filler_tokens: Sequence[int],
    seq_len: int,
    n_trials: int,
    seed: int,
) -> List[Tuple[List[int], List[int], str]]:
    """Build deterministic passkey-in-haystack trials using real prose filler tokens."""
    import random

    rng = random.Random(seed)
    trials: List[Tuple[List[int], List[int], str]] = []
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    prefix_intro = tok.encode(
        "Read the following document carefully and remember the hidden passkey.\n\n",
        add_special_tokens=False,
    )
    suffix_prompt = tok.encode(
        "\n\nQuestion: What is the hidden 5-digit passkey mentioned above?\nAnswer: The passkey is ",
        add_special_tokens=False,
    )
    filler_len = len(filler_tokens)

    for i in range(n_trials):
        code = f"{rng.randint(10000, 99999)}"
        needle = tok.encode(
            f"\n\n[IMPORTANT NOTE: The hidden 5-digit passkey is {code}. Remember {code}.]\n\n",
            add_special_tokens=False,
        )
        ans_ids = tok.encode(code, add_special_tokens=False)
        fixed_len = len(bos) + len(prefix_intro) + len(needle) + len(suffix_prompt) + len(ans_ids)
        budget = max(32, seq_len - fixed_len)
        depth_frac = 0.10 + 0.80 * ((i + 0.5) / max(1, n_trials))
        pre_len = int(round(budget * depth_frac))
        post_len = budget - pre_len

        start = (i * 19997 + seq_len * 13) % max(1, filler_len - budget - 16)
        pre_fill = list(filler_tokens[start : start + pre_len])
        post_fill = list(filler_tokens[start + pre_len : start + pre_len + post_len])
        prompt_ids = bos + prefix_intro + pre_fill + needle + post_fill + suffix_prompt
        trials.append((prompt_ids, ans_ids, code))
    return trials


@app.function(image=image, gpu="H100", timeout=1800, volumes={"/hf_cache": hf_cache_vol})
def run_r0_on_h100() -> Dict[str, Any]:
    import sys

    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from helical_surgery.olmo2_surgery import (
        EvictionPlan,
        build_eviction_plan,
        install_olmo2_surgery,
        profile_olmo2_planes_and_heads,
        set_surgery_mode,
    )

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Step R0 Diagnostic on {gpu_name} | {MODEL_ID} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    hf_cache_vol.commit()

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(cfg.num_key_value_heads)
    d_head = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads)
    max_pos = int(cfg.max_position_embeddings)
    rope_theta = getattr(cfg, "rope_theta", None)
    if rope_theta is None and hasattr(cfg, "rope_parameters") and isinstance(cfg.rope_parameters, dict):
        rope_theta = cfg.rope_parameters.get("rope_theta")
    print(
        f"Config: L={n_layers}, H={n_heads}, H_kv={n_kv_heads}, d_head={d_head}, "
        f"max_pos={max_pos}, rope_theta={rope_theta}",
        flush=True,
    )

    # 1. Verify exact step-0 parity of our wrapper BEFORE running any diagnostics
    parity_ids = torch.randint(10, 10000, (2, 128), device=device)
    with torch.no_grad():
        ref_logits = model(input_ids=parity_ids, use_cache=False).logits.float()

    wrappers = install_olmo2_surgery(model)
    set_surgery_mode(wrappers, "stock")
    with torch.no_grad():
        wrap_logits = model(input_ids=parity_ids, use_cache=False).logits.float()

    parity_max_diff = (ref_logits - wrap_logits).abs().max().item()
    parity_mean_diff = (ref_logits - wrap_logits).abs().mean().item()
    print(f"Wrapper stock parity check: max_diff={parity_max_diff:.6f}, mean_diff={parity_mean_diff:.6f}", flush=True)
    if parity_max_diff > 0.05:
        raise RuntimeError(f"Wrapper stock parity failed! max_diff={parity_max_diff}")

    # 2. Build strictly disjoint calibration & evaluation datasets
    print("Loading strictly disjoint FineWeb-Edu stream + WikiText-103 test...", flush=True)
    bos_id = tok.bos_token_id
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    fw_stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    cal_buf: List[int] = []
    val4k_buf: List[int] = []
    doc16k_list: List[List[int]] = []
    filler_buf: List[int] = []

    need_cal = 16 * 4096
    need_val4k = 32 * 4096
    need_doc16k = 16
    need_filler = 120_000

    n_docs_seen = 0
    for ex in fw_stream:
        n_docs_seen += 1
        ids = tok.encode(ex["text"], add_special_tokens=False)
        if not ids:
            continue
        # First collect long single documents (>= 16,384 tokens) strictly disjoint from cal/val4k
        if len(ids) >= 16384 and len(doc16k_list) < need_doc16k:
            doc = ([bos_id] if bos_id is not None else []) + ids
            doc16k_list.append(doc[:16384])
            continue
        # Next fill calibration buffer, then val4k buffer, then passkey prose filler (all strictly disjoint!)
        if len(cal_buf) < need_cal:
            if bos_id is not None:
                cal_buf.append(bos_id)
            cal_buf.extend(ids)
            cal_buf.append(eos_id)
        elif len(val4k_buf) < need_val4k:
            if bos_id is not None:
                val4k_buf.append(bos_id)
            val4k_buf.extend(ids)
            val4k_buf.append(eos_id)
        elif len(filler_buf) < need_filler:
            filler_buf.extend(ids)
            filler_buf.append(eos_id)

        if (
            len(cal_buf) >= need_cal
            and len(val4k_buf) >= need_val4k
            and len(doc16k_list) >= need_doc16k
            and len(filler_buf) >= need_filler
        ):
            break
        if n_docs_seen >= 60_000:
            break

    print(
        f"Collected FineWeb after {n_docs_seen} docs: cal={len(cal_buf)}, val4k={len(val4k_buf)}, "
        f"doc16k={len(doc16k_list)}, filler={len(filler_buf)}",
        flush=True,
    )
    cal_seqs = torch.tensor(cal_buf[:need_cal], dtype=torch.long).view(16, 4096)
    val4k_seqs = torch.tensor(val4k_buf[:need_val4k], dtype=torch.long).view(32, 4096)
    doc16k_seqs = torch.tensor(doc16k_list, dtype=torch.long)  # (N_doc, 16384)

    # WikiText-103 test split (standard OOD text control)
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test", cache_dir="/hf_cache")
    wt_text = "\n\n".join(x for x in wt_ds["text"] if x and x.strip())
    wt_ids = tok.encode(wt_text, add_special_tokens=False)
    n_wt_blocks = len(wt_ids) // 4096
    wt4k_seqs = torch.tensor(wt_ids[: n_wt_blocks * 4096], dtype=torch.long).view(n_wt_blocks, 4096)
    print(f"WikiText-103 test: {len(wt_ids)} tokens -> {n_wt_blocks} blocks of 4096", flush=True)

    # Passkey trials at 2k, 4k, 8k, 16k
    passkey_sets = {
        T: _build_passkey_trials(tok, filler_buf, seq_len=T, n_trials=24, seed=1000 + T)
        for T in (2048, 4096, 8192, 16384)
    }

    # 3. Profile plane energies & head attention geometry on calibration split ONLY
    t_prof = time.time()
    cal_batches = [cal_seqs[i : i + 2] for i in range(0, len(cal_seqs), 2)]
    prof = profile_olmo2_planes_and_heads(model, wrappers, cal_batches, device=device, n_query_samples=128)
    print(f"Calibration profiling completed in {time.time() - t_prof:.1f}s", flush=True)

    e_qk = prof["e_qk"]              # (L, H, 64)
    logit_std = prof["logit_std"]    # (L, H, 64)
    roles = prof["roles"]

    # Build eviction plans
    plans: Dict[str, Optional[EvictionPlan]] = {
        "stock_rope": None,
        "drope_step0": None,
        "evict_blind_last2": build_eviction_plan("evict_blind_last2", "blind_last2", n_layers, n_heads, d_head),
        "evict_blind_first2": build_eviction_plan("evict_blind_first2", "blind_first2", n_layers, n_heads, d_head),
        "evict_layer_min_qk": build_eviction_plan("evict_layer_min_qk", "layer_min_qk", n_layers, n_heads, d_head, e_qk=e_qk),
        "evict_head_min_qk": build_eviction_plan("evict_head_min_qk", "head_min_qk", n_layers, n_heads, d_head, e_qk=e_qk),
        "evict_layer_min_logit_std": build_eviction_plan(
            "evict_layer_min_logit_std", "layer_min_logit_std", n_layers, n_heads, d_head, logit_std=logit_std
        ),
        "evict_head_min_logit_std": build_eviction_plan(
            "evict_head_min_logit_std", "head_min_logit_std", n_layers, n_heads, d_head, logit_std=logit_std
        ),
    }

    # Diagnostic peek: evict_head_min_logit_std + strip RoPE ONLY on the 2 calibrated vault heads per layer
    vault_mask = torch.zeros((n_layers, n_heads), dtype=torch.bool)
    for l, vh in enumerate(roles.vault_heads):
        for h in vh:
            vault_mask[l, h] = True
    plans["partial_nope_2vault"] = build_eviction_plan(
        "partial_nope_2vault",
        "head_min_logit_std",
        n_layers,
        n_heads,
        d_head,
        logit_std=logit_std,
        nope_head_mask=vault_mask,
    )

    @torch.no_grad()
    def eval_lm_nll(seqs: torch.Tensor, batch_size: int = 4) -> Dict[str, float]:
        total_loss = 0.0
        total_tok = 0
        for i in range(0, len(seqs), batch_size):
            x = seqs[i : i + batch_size].to(device)
            logits = model(input_ids=x, use_cache=False).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = x[:, 1:].contiguous()
            loss_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                reduction="sum",
            ).item()
            total_loss += loss_sum
            total_tok += shift_labels.numel()
        nll = total_loss / max(1, total_tok)
        return {"nll": round(nll, 5), "ppl": round(math.exp(min(nll, 20.0)), 3), "n_tokens": int(total_tok)}

    @torch.no_grad()
    def eval_doc16k(seqs: torch.Tensor) -> Dict[str, Any]:
        # Evaluate 1 document at a time to avoid OOM at T=16,384
        q_losses = [[], [], [], []]
        for i in range(len(seqs)):
            x = seqs[i : i + 1].to(device)
            logits = model(input_ids=x, use_cache=False).logits
            shift_logits = logits[0, :-1, :].float()
            shift_labels = x[0, 1:]
            tok_nll = F.cross_entropy(shift_logits, shift_labels, reduction="none")  # (16383,)
            bounds = [0, 4096, 8192, 12288, len(tok_nll)]
            for qi in range(4):
                q_losses[qi].append(tok_nll[bounds[qi] : bounds[qi + 1]].mean().item())
        q_means = [round(float(np.mean(ql)), 5) for ql in q_losses]
        q_ses = [round(float(np.std(ql, ddof=1) / math.sqrt(len(ql))), 5) if len(ql) > 1 else 0.0 for ql in q_losses]
        return {
            "n_docs": int(len(seqs)),
            "quarter_means_nats": q_means,
            "quarter_se_nats": q_ses,
            "q4_minus_q1": round(q_means[3] - q_means[0], 5),
            "all_mean_nats": round(float(np.mean(q_means)), 5),
        }

    @torch.no_grad()
    def eval_passkey(horizons: Sequence[int]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for T in horizons:
            trials = passkey_sets[T]
            exact_hits = 0
            nll_list = []
            for prompt_ids, ans_ids, _ in trials:
                full_ids = prompt_ids + ans_ids
                x = torch.tensor([full_ids], dtype=torch.long, device=device)
                logits = model(input_ids=x, use_cache=False).logits[0]  # (L, V)
                p_len = len(prompt_ids)
                a_len = len(ans_ids)
                pred_logits = logits[p_len - 1 : p_len - 1 + a_len].float()
                target = torch.tensor(ans_ids, dtype=torch.long, device=device)
                nll_list.append(F.cross_entropy(pred_logits, target).item())
                pred_ids = pred_logits.argmax(dim=-1).tolist()
                if pred_ids == ans_ids:
                    exact_hits += 1
            out[f"T{T}"] = {
                "acc": round(exact_hits / max(1, len(trials)), 4),
                "hits": exact_hits,
                "n": len(trials),
                "ans_nll": round(float(np.mean(nll_list)), 4),
            }
        return out

    # 4. Evaluate all Step-0 conditions
    results_by_cond: Dict[str, Any] = {}
    full_eval_conds = {
        "stock_rope",
        "drope_step0",
        "evict_blind_last2",
        "evict_head_min_qk",
        "evict_head_min_logit_std",
        "partial_nope_2vault",
    }

    for cond_name, plan in plans.items():
        tc = time.time()
        if cond_name == "stock_rope":
            set_surgery_mode(wrappers, "stock")
        elif cond_name == "drope_step0":
            set_surgery_mode(wrappers, "drope")
        else:
            set_surgery_mode(wrappers, "evict", plan=plan)

        fw4k = eval_lm_nll(val4k_seqs, batch_size=4)
        wt4k = eval_lm_nll(wt4k_seqs, batch_size=4)
        entry: Dict[str, Any] = {
            "fineweb_4k": fw4k,
            "wikitext103_4k": wt4k,
        }
        if cond_name in full_eval_conds:
            entry["doc16k"] = eval_doc16k(doc16k_seqs)
            pk_horizons = (2048, 4096, 8192, 16384) if cond_name in ("stock_rope", "drope_step0", "evict_head_min_logit_std", "partial_nope_2vault") else (2048, 4096)
            entry["passkey"] = eval_passkey(pk_horizons)
        else:
            entry["passkey"] = eval_passkey((4096,))
        entry["wall_sec"] = round(time.time() - tc, 2)
        results_by_cond[cond_name] = entry
        print(
            f"[{cond_name:26s}] FW4k={fw4k['nll']:.5f} (PPL {fw4k['ppl']:.2f}) | "
            f"WT103={wt4k['nll']:.5f} | PK4k={entry['passkey']['T4096']['acc']:.3f} | "
            f"wall={entry['wall_sec']:.1f}s",
            flush=True,
        )

    # Summarize plane energy spectrum & which planes got picked
    plane_summary = {
        "global_e_qk_by_plane": [round(float(x), 6) for x in e_qk.mean(dim=(0, 1)).tolist()],
        "global_logit_std_by_plane": [round(float(x), 6) for x in logit_std.mean(dim=(0, 1)).tolist()],
        "evict_layer_min_qk_planes": [plans["evict_layer_min_qk"].planes[l, 0].tolist() for l in range(n_layers)],
        "evict_layer_min_logit_std_planes": [plans["evict_layer_min_logit_std"].planes[l, 0].tolist() for l in range(n_layers)],
        "evict_head_min_logit_std_hist": torch.bincount(
            plans["evict_head_min_logit_std"].planes.reshape(-1), minlength=d_head // 2
        ).tolist(),
        "evict_head_min_qk_hist": torch.bincount(
            plans["evict_head_min_qk"].planes.reshape(-1), minlength=d_head // 2
        ).tolist(),
        "last2_planes_rank_in_global_e_qk": {
            "plane_62_val": round(float(e_qk.mean(dim=(0, 1))[62]), 6),
            "plane_63_val": round(float(e_qk.mean(dim=(0, 1))[63]), 6),
            "global_min_plane": int(e_qk.mean(dim=(0, 1)).argmin().item()),
            "global_max_plane": int(e_qk.mean(dim=(0, 1)).argmax().item()),
        },
        "last2_planes_rank_in_global_logit_std": {
            "plane_62_val": round(float(logit_std.mean(dim=(0, 1))[62]), 6),
            "plane_63_val": round(float(logit_std.mean(dim=(0, 1))[63]), 6),
            "global_min_plane": int(logit_std.mean(dim=(0, 1)).argmin().item()),
            "global_max_plane": int(logit_std.mean(dim=(0, 1)).argmax().item()),
        },
    }

    # Gate verdicts (strictly per PREREG_R0.md)
    stock_fw = results_by_cond["stock_rope"]["fineweb_4k"]["nll"]
    stock_wt = results_by_cond["stock_rope"]["wikitext103_4k"]["nll"]
    stock_pk4k = results_by_cond["stock_rope"]["passkey"]["T4096"]["acc"]
    drope_shock_fw = results_by_cond["drope_step0"]["fineweb_4k"]["nll"] - stock_fw
    stock_q4_q1 = results_by_cond["stock_rope"]["doc16k"]["q4_minus_q1"]

    cal_candidates = ["evict_layer_min_qk", "evict_head_min_qk", "evict_layer_min_logit_std", "evict_head_min_logit_std"]
    best_cal = min(cal_candidates, key=lambda c: results_by_cond[c]["fineweb_4k"]["nll"])
    best_d_fw = results_by_cond[best_cal]["fineweb_4k"]["nll"] - stock_fw
    best_d_wt = results_by_cond[best_cal]["wikitext103_4k"]["nll"] - stock_wt
    best_d_pk4k = results_by_cond[best_cal]["passkey"]["T4096"]["acc"] - stock_pk4k
    shock_ratio = drope_shock_fw / max(abs(best_d_fw), 1e-6)

    gates = {
        "best_calibrated_method": best_cal,
        "best_delta_fw4k_nats": round(best_d_fw, 5),
        "best_delta_wt103_nats": round(best_d_wt, 5),
        "best_delta_pk4k": round(best_d_pk4k, 4),
        "drope_delta_fw4k_nats": round(drope_shock_fw, 5),
        "drope_over_best_shock_ratio": round(shock_ratio, 1),
        "stock_doc16k_q4_minus_q1": round(stock_q4_q1, 5),
        "gate_R0_1_pass": bool(best_d_fw <= 0.010 and best_d_wt <= 0.015 and best_d_pk4k >= -0.02),
        "gate_R0_2_pass": bool(shock_ratio >= 10.0),
        "gate_R0_3_pass": bool(stock_q4_q1 >= 0.50),
        "hard_kill_triggered": bool(best_d_fw > 0.050 or best_d_wt > 0.050),
    }

    wall_total = time.time() - t0
    return {
        "meta": {
            "model_id": MODEL_ID,
            "gpu": gpu_name,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "d_head": d_head,
            "max_position_embeddings": max_pos,
            "rope_theta": rope_theta,
            "wrapper_stock_parity_max_diff": round(parity_max_diff, 6),
            "wrapper_stock_parity_mean_diff": round(parity_mean_diff, 6),
            "total_wall_sec": round(wall_total, 2),
            "est_usd": round(wall_total * H100_RATE_PER_SEC, 4),
        },
        "gates": gates,
        "conditions": results_by_cond,
        "plane_summary": plane_summary,
        "head_roles": {
            "vault_heads": roles.vault_heads,
            "ruler_heads": roles.ruler_heads,
            "sink_heads": roles.sink_heads,
            "layer_mean_dist": [round(float(x), 1) for x in prof["mean_dist"].mean(dim=1).tolist()],
            "layer_max_long_mass": [round(float(x), 4) for x in prof["long_mass"].max(dim=1).values.tolist()],
            "layer_max_sink_mass": [round(float(x), 4) for x in prof["bos_sink_mass"].max(dim=1).values.tolist()],
            "layer_max_local_mass": [round(float(x), 4) for x in prof["local_mass"].max(dim=1).values.tolist()],
        },
        "full_head_stats": roles.stats,
    }


def _render_markdown(res: Dict[str, Any]) -> str:
    m = res["meta"]
    g = res["gates"]
    conds = res["conditions"]
    stock_fw = conds["stock_rope"]["fineweb_4k"]["nll"]
    stock_wt = conds["stock_rope"]["wikitext103_4k"]["nll"]

    lines = [
        f"# Step R0 Summary — Zero-Shock RoPE-to-Helical Surgery Diagnostic (`{m['model_id']}`)",
        "",
        f"- **GPU:** `{m['gpu']}` | **Wall:** `{m['total_wall_sec']}s` | **Est. Spend:** **`\\${m['est_usd']:.3f}`**",
        f"- **Wrapper Stock Parity:** `max_diff = {m['wrapper_stock_parity_max_diff']}`, `mean_diff = {m['wrapper_stock_parity_mean_diff']}`",
        f"- **Pre-Registered Gates:** "
        f"`R0-1` (**{'PASS' if g['gate_R0_1_pass'] else 'FAIL'}**, best=`{g['best_calibrated_method']}`: `ΔFW4k={g['best_delta_fw4k_nats']:+.5f}`, `ΔWT103={g['best_delta_wt103_nats']:+.5f}`, `ΔPK4k={g['best_delta_pk4k']:+.3f}`) | "
        f"`R0-2` (**{'PASS' if g['gate_R0_2_pass'] else 'FAIL'}**, DroPE/Best shock = **`{g['drope_over_best_shock_ratio']}×`**) | "
        f"`R0-3` (**{'PASS' if g['gate_R0_3_pass'] else 'FAIL'}**, stock `16k Q4-Q1 = {g['stock_doc16k_q4_minus_q1']:+.5f}`)",
        "",
        "## 1. Step-0 Zero-Update Shock Table",
        "",
        "| Condition | FW-4k NLL (`Δ` vs stock) | WT-103 NLL (`Δ` vs stock) | `PK 4k` | `PK 16k` | `doc16k` `Q1 → Q4` |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for cname, c in conds.items():
        fw = c["fineweb_4k"]["nll"]
        wt = c["wikitext103_4k"]["nll"]
        pk4 = c["passkey"]["T4096"]["acc"]
        pk16 = c["passkey"]["T16384"]["acc"] if "T16384" in c["passkey"] else None
        pk16_s = f"`{pk16:.3f}`" if pk16 is not None else "—"
        if "doc16k" in c:
            q = c["doc16k"]["quarter_means_nats"]
            d16_s = f"`{q[0]:.3f} → {q[1]:.3f} → {q[2]:.3f} → {q[3]:.3f}`"
        else:
            d16_s = "—"
        lines.append(
            f"| `{cname}` | `{fw:.5f}` (`{fw - stock_fw:+.5f}`) | `{wt:.5f}` (`{wt - stock_wt:+.5f}`) | "
            f"`{pk4:.3f}` | {pk16_s} | {d16_s} |"
        )

    ps = res["plane_summary"]
    lines.extend(
        [
            "",
            "## 2. Plane-Energy Spectrum & Blind `[:-2]` Trap Check",
            "",
            f"- Global `E_qk`: `plane_62={ps['last2_planes_rank_in_global_e_qk']['plane_62_val']}`, "
            f"`plane_63={ps['last2_planes_rank_in_global_e_qk']['plane_63_val']}`, "
            f"min=`plane_{ps['last2_planes_rank_in_global_e_qk']['global_min_plane']}`, "
            f"max=`plane_{ps['last2_planes_rank_in_global_e_qk']['global_max_plane']}`",
            f"- Global `σ_logit`: `plane_62={ps['last2_planes_rank_in_global_logit_std']['plane_62_val']}`, "
            f"`plane_63={ps['last2_planes_rank_in_global_logit_std']['plane_63_val']}`, "
            f"min=`plane_{ps['last2_planes_rank_in_global_logit_std']['global_min_plane']}`, "
            f"max=`plane_{ps['last2_planes_rank_in_global_logit_std']['global_max_plane']}`",
            f"- Per-layer min `σ_logit` planes: `{ps['evict_layer_min_logit_std_planes']}`",
            "",
            "## 3. Pretrained Head-Role Discovery (Per-Layer Summary)",
            "",
            f"- Calibrated `vault_heads` (2/layer): `{res['head_roles']['vault_heads']}`",
            f"- Calibrated `ruler_heads` (2/layer): `{res['head_roles']['ruler_heads']}`",
            f"- Max non-BOS long-range mass/layer: `{res['head_roles']['layer_max_long_mass']}`",
            f"- Max BOS sink mass/layer: `{res['head_roles']['layer_max_sink_mass']}`",
        ]
    )
    return "\n".join(lines) + "\n"


@app.local_entrypoint()
def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res = run_r0_on_h100.remote()
    OUT_JSON.write_text(json.dumps(res, indent=2))
    md = _render_markdown(res)
    OUT_MD.write_text(md)
    print("\n" + md)
    print(f"Saved: {OUT_JSON} and {OUT_MD}")
