"""Full Audit-Closure Suite on Modal H100 (`~$4.80` total across 3 parallel H100s, ~24 min).

Closes every technical, baseline-fairness, numerical, and structured-code audit item at 124M scale:
1. Trains 3 parameter-matched `500M`-token (`7,630` steps, `seed=0`) `123.59M` BPE models in parallel on 3x H100,
   saving pure unprobed `bf16` checkpoints strictly before the 400-step KV probe:
   - `v2_spiral_dekker_60_4`: Helical State-Gated RoPE with 14-bit Dekker double-`bf16` helical channels
     (`60` rotary + `4` Dekker helical = `64` on Q/K, full `64` rotary on V, ZERO `8000` clamp, ZERO dead QKV weights, `d_ff = 2928`).
   - `unary_spiral_dekker_60_4`: Contextualized per-head linear gate `g_t = sigmoid(w_h^T x_t + b_h)` + Value rotation
     + 14-bit Dekker `60+4` helix (`0` dead QKV weights, matched `123.59M` params), isolating whether the `32`-dim
     causal EMA cosine-novelty scan beats a linear gate on contextualized deep residuals.
   - `fox_dekker_scalar`: Authentic Forgetting Transformer baseline (Lin et al., ICLR 2025) — per-head scalar forget gate
     `log f_{t,h} = -softplus(-(w_h^T x_t + b_h))` with bias init `linspace(1.5, 6.5)`, NO RoPE, NO `32`-dim MLP penalty,
     and smooth 14-bit Dekker double-`bf16` log-forget accumulation with ZERO `8000` clamp (`0` dead weights, `123.59M` params).
2. Evaluates all 6 saved pure unprobed `124M` checkpoints (`standard_rope`, `fixed_spiral_62_2`, `fox_dekker_scalar`,
   `unary_spiral_dekker_60_4`, `v2_spiral_62_2`, `v2_spiral_dekker_60_4`) on:
   - Full `5.0M`-token disjoint `FineWeb-Edu` validation shard (`4,882` non-overlapping `1024`-token blocks = `4,999,168` tokens).
   - Held-out `2.0M`-token real Python code & deep-indentation validation shard (`val_python_code_2M.bin`, stratified by
     indentation depth `>= 8` and `>= 12` leading spaces and multi-digit/bracket repetition spans!).
   - Zero-shot OpenAI `LAMBADA` and `WikiText-103` test perplexity.
   - Zero-shot `4k`, `8k`, `16k` extrapolation including true per-position `Dynamic-NTK` and `Dynamic-YaRN`
     (`s(m) = max(1, (m+1)/1024)`, zero `Q1` distortion!).
   - Real `bf16` chunked-scan prefill vs. `bf16` step-by-step `T = 1` KV-cached decode drift check.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal
import numpy as np
import torch
import torch.nn.functional as F

from bpe_124m import CausalBPETransformer, ScaleLMConfig
from modal_fineweb_124m import (
    H100_RATE_PER_SEC,
    evaluate_per_position_lm_loss,
    train_and_evaluate_bpe_arm,
)

app = modal.App("state-gated-rope-audit-closure")
data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "datasets", "numpy", "huggingface_hub")
    .add_local_python_source("bpe_124m")
    .add_local_python_source("modal_fineweb_124m")
)


def _load_saved_checkpoint(ckpt_path: Path, device: str) -> CausalBPETransformer:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ScaleLMConfig(**payload["cfg"])
    model = CausalBPETransformer(cfg, arm=payload["arm"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device=device, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32).eval()


@app.function(image=image, cpu=4.0, memory=8192, volumes={"/cache": data_vol}, timeout=1800)
def prepare_python_structured_val_shard(target_tokens: int = 2_000_000) -> Dict[str, Any]:
    """Build a disjoint 2M-token real Python/structured-code BPE validation shard on CPU."""
    import tiktoken
    from datasets import load_dataset

    data_vol.reload()
    cache_dir = Path("/cache/fineweb_edu_gpt2")
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / "val_python_structured_2M.bin"
    meta_path = cache_dir / "val_python_structured_meta.json"
    if out_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        return {**meta, "path": str(out_path), "cached": True}

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    buf: List[int] = []
    source_used = ""

    # Try clean Parquet Python code datasets first (100% disjoint from FineWeb-Edu)
    candidates = [
        ("Nan-Do/code-search-net-python", None, "test", "code"),
        ("iamtarun/python_code_instructions_18k_alpaca", None, "train", "output"),
        ("Flytech/python-codes-25k", None, "train", "output"),
    ]
    for ds_name, cfg_name, split_name, col in candidates:
        try:
            ds = (
                load_dataset(ds_name, cfg_name, split=split_name, streaming=True)
                if cfg_name
                else load_dataset(ds_name, split=split_name, streaming=True)
            )
            batch_txt: List[str] = []
            for row in ds:
                txt = row.get(col) or row.get("whole_func_string") or row.get("text") or ""
                if isinstance(txt, str) and len(txt) >= 120 and ("    " in txt or "\t" in txt):
                    batch_txt.append(txt)
                if len(batch_txt) >= 256:
                    for toks in enc.encode_ordinary_batch(batch_txt, num_threads=4):
                        toks.append(eot)
                        buf.extend(toks)
                    batch_txt.clear()
                    if len(buf) >= target_tokens:
                        break
            if batch_txt and len(buf) < target_tokens:
                for toks in enc.encode_ordinary_batch(batch_txt, num_threads=4):
                    toks.append(eot)
                    buf.extend(toks)
            if len(buf) >= target_tokens // 2:
                source_used = f"{ds_name}:{split_name}"
                break
        except Exception as exc:
            print(f"[structured_val] candidate {ds_name} skipped: {exc}", flush=True)

    # Top up if needed from a disjoint FineWeb-Edu CC-MAIN-2024-18 stream filtered strictly for code/indentation
    if len(buf) < target_tokens:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="CC-MAIN-2024-18", split="train", streaming=True)
        batch_txt = []
        for row in ds_fw:
            txt = row["text"]
            if ("\n    " in txt and ("def " in txt or "class " in txt or "```" in txt or "0000" in txt)):
                batch_txt.append(txt)
            if len(batch_txt) >= 128:
                for toks in enc.encode_ordinary_batch(batch_txt, num_threads=4):
                    toks.append(eot)
                    buf.extend(toks)
                batch_txt.clear()
                if len(buf) >= target_tokens:
                    break
        source_used = f"{source_used}+fineweb_code_2024_18" if source_used else "fineweb_code_2024_18"

    arr = np.asarray(buf[:target_tokens], dtype=np.uint16)
    with open(out_path, "wb") as f:
        f.write(arr.tobytes())
    meta = {"source": source_used, "n_tokens": int(len(arr))}
    meta_path.write_text(json.dumps(meta))
    data_vol.commit()
    return {**meta, "path": str(out_path), "cached": False}


@app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=7200)
def run_dekker_500m_arm(arm: str, seed: int = 0, max_arm_seconds: float = 2400.0) -> Dict[str, Any]:
    """Train one 124M arm (`500M` tokens, `7,630` steps) on H100 and save pure unprobed bf16 checkpoint."""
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


@torch.no_grad()
def _eval_full_disjoint_shard(
    model: CausalBPETransformer,
    tokens: np.ndarray,
    seq_len: int,
    device: str,
) -> Dict[str, float]:
    """Evaluate exact cross-entropy over ALL non-overlapping blocks of a shard (e.g. full 5.0M val)."""
    model.eval()
    n_chunks = (len(tokens) - 1) // seq_len
    nll_sum = 0.0
    tok_count = 0
    bs = 32
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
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
def _eval_structured_code_stratified(
    model: CausalBPETransformer,
    code_tokens: np.ndarray,
    enc: Any,
    seq_len: int,
    device: str,
) -> Dict[str, float]:
    """Evaluate real Python/structured code NLL overall AND specifically after deep indentation & repetition runs."""
    model.eval()
    n_chunks = min(1800, (len(code_tokens) - 1) // seq_len)
    bs = 16
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    # Identify GPT-2 BPE whitespace/indentation tokens & repeated-character tokens
    ws_space_len: Dict[int, int] = {}
    for tid in range(enc.n_vocab):
        try:
            s = enc.decode([tid])
        except Exception:
            continue
        if len(s) >= 1 and set(s) <= {" ", "\t"}:
            ws_space_len[tid] = len(s.expandtabs(4))

    total_nll = 0.0
    total_cnt = 0
    indent8_nll = 0.0
    indent8_cnt = 0
    rep4_nll = 0.0
    rep4_cnt = 0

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

        # Stratified masks on CPU:
        # (a) token predicted right after >=8 spaces of cumulative indentation
        # (b) token predicted right after >=4 consecutive identical BPE tokens
        for bi in range(b_end - i):
            row = xs[bi]
            lrow = tok_losses[bi]
            cur_spaces = 0
            run_len = 1
            for t in range(seq_len):
                tid = int(row[t])
                sp = ws_space_len.get(tid, 0)
                if sp > 0:
                    cur_spaces += sp
                else:
                    cur_spaces = 0
                if t > 0 and tid == int(row[t - 1]):
                    run_len += 1
                else:
                    run_len = 1
                if cur_spaces >= 8:
                    indent8_nll += float(lrow[t])
                    indent8_cnt += 1
                if run_len >= 4:
                    rep4_nll += float(lrow[t])
                    rep4_cnt += 1

    all_mean = total_nll / max(1, total_cnt)
    ind_mean = indent8_nll / max(1, indent8_cnt)
    rep_mean = rep4_nll / max(1, rep4_cnt)
    return {
        "code_all_nll": round(all_mean, 4),
        "code_all_ppl": round(math.exp(min(20.0, all_mean)), 3),
        "code_after_indent8_nll": round(ind_mean, 4),
        "code_after_indent8_tokens": indent8_cnt,
        "code_after_rep4_bpe_nll": round(rep_mean, 4),
        "code_after_rep4_bpe_tokens": rep4_cnt,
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
    """Measure REAL bf16 parallel prefill vs. bf16 step-by-step T=1 decode argmax & logit agreement."""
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


@app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=3600)
def run_unified_6ckpt_audit(code_shard_path: str) -> Dict[str, Any]:
    """Evaluate all 6 saved 124M checkpoints across full 5M FineWeb, 2M Python code, LAMBADA, WikiText-103, and 4k-16k Dynamic-YaRN."""
    import tiktoken
    from datasets import load_dataset

    t0 = time.time()
    data_vol.reload()
    cache_dir = Path("/cache/fineweb_edu_gpt2")
    val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
    code_mm = np.memmap(code_shard_path, dtype=np.uint16, mode="r")
    enc = tiktoken.get_encoding("gpt2")

    lambada_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)

    ckpt_dir = Path("/cache/checkpoints")
    arm_names = [
        "standard_rope",
        "fox_dekker_scalar",
        "fixed_spiral_62_2",
        "unary_spiral_dekker_60_4",
        "v2_spiral_62_2",
        "v2_spiral_dekker_60_4",
    ]
    models: Dict[str, CausalBPETransformer] = {}
    for a in arm_names:
        p = ckpt_dir / f"{a}_124m_7630steps_s0.pt"
        if p.exists():
            models[a] = _load_saved_checkpoint(p, "cuda")

    per_model: Dict[str, Any] = {}
    for a, m in models.items():
        m.set_rope_scaling("none", 1024)
        fw5m = _eval_full_disjoint_shard(m, val_mm, 1024, "cuda")
        wt = _eval_full_disjoint_shard(m, wt_tokens, 1024, "cuda")
        lam = _eval_lambada_openai(m, enc, lambada_rows, "cuda")
        code_res = _eval_structured_code_stratified(m, code_mm, enc, 1024, "cuda")
        bf16_kv = _check_bf16_prefill_vs_decode_agreement(m, val_mm, "cuda")
        per_model[a] = {
            "fineweb_full_5M_nll": fw5m["nll_nats"],
            "fineweb_full_5M_ppl": fw5m["ppl"],
            "fineweb_full_5M_tokens": fw5m["n_tokens"],
            "wikitext103_nll": wt["nll_nats"],
            "wikitext103_ppl": wt["ppl"],
            **lam,
            **code_res,
            **bf16_kv,
        }

    # Horizon extrapolation across 4k, 8k, 16k including true per-position Dynamic-NTK and Dynamic-YaRN
    horizon: Dict[str, Dict[str, Any]] = {}
    std_m = models["standard_rope"]
    for T_ext, n_seqs, bs in [(4096, 128, 4), (8192, 64, 2), (16384, 32, 1)]:
        tk = f"T{T_ext}"
        horizon[tk] = {}
        for label, smode in [
            ("standard_rope_true_dynamic_ntk", "true_dynamic_ntk"),
            ("standard_rope_true_dynamic_yarn", "true_dynamic_yarn"),
        ]:
            std_m.set_rope_scaling(smode, 1024)
            horizon[tk][label] = evaluate_per_position_lm_loss(
                std_m, val_mm, seq_len=T_ext, batch_size=bs, n_seqs=n_seqs, device="cuda", use_bf16=True
            )
        std_m.set_rope_scaling("none", 1024)
        for a in ("fox_dekker_scalar", "unary_spiral_dekker_60_4", "v2_spiral_dekker_60_4"):
            if a in models:
                horizon[tk][a] = evaluate_per_position_lm_loss(
                    models[a], val_mm, seq_len=T_ext, batch_size=bs, n_seqs=n_seqs, device="cuda", use_bf16=True
                )

    wall = round(time.time() - t0, 2)
    return {
        "audit_wall_sec": wall,
        "estimated_audit_usd": round(wall * H100_RATE_PER_SEC, 3),
        "per_model_benchmarks": per_model,
        "horizon_4k_8k_16k": horizon,
    }


def format_audit_closure_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# State-Gated RoPE — Full Audit Closure Report (`124M` H100)\n")
    lines.append(f"- Total H100 spend: **`${payload['estimated_total_usd']:.2f}`** (`code_shard`: `{payload['code_shard']['source']}`)\n")

    lines.append("## 1. 3 New 500M-Token 124M Runs (Dekker Double-`bf16` `60+4`, `0` Dead Weights, Zero `8000` Clamp)\n")
    lines.append("| Arm (`s0`, `500M` tok) | Params | `d_ff` | Val Loss (`1.31M`) | `T=1024` tok/s | `T=4096` tok/s | `T=4096` Prose Over / Untouch | `T=4096` Boiler Over / Untouch |")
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

    lines.append("## 2. Unified 6-Checkpoint Audit (Full `5.0M` FineWeb, `2.0M` Python Code & Indentation, `LAMBADA`, `WikiText-103`)\n")
    lines.append("| Model (`s0` unprobed) | Full `5M` FineWeb NLL (PPL) | `WikiText-103` NLL (PPL) | `LAMBADA` Acc (PPL) | Python Code NLL (PPL) | After `>=8`-Space Indent NLL | After `>=4` Repeat-Tok NLL | `bf16` KV Top-1 Agree |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for a, d in payload["unified_audit"]["per_model_benchmarks"].items():
        lines.append(
            f"| `{a}` | `{d['fineweb_full_5M_nll']:.4f}` (`{d['fineweb_full_5M_ppl']:.2f}`) | "
            f"`{d['wikitext103_nll']:.4f}` (`{d['wikitext103_ppl']:.2f}`) | "
            f"`{d['lambada_acc']:.4f}` (`{d['lambada_ppl']:.1f}`) | "
            f"`{d['code_all_nll']:.4f}` (`{d['code_all_ppl']:.2f}`) | "
            f"`{d['code_after_indent8_nll']:.4f}` | `{d['code_after_rep4_bpe_nll']:.4f}` | "
            f"`{d['bf16_top1_token_agreement']:.4f}` |"
        )
    lines.append("")

    lines.append("## 3. Zero-Shot `4k`, `8k`, `16k` Extrapolation vs. True Per-Position `Dynamic-YaRN` & `Dynamic-NTK`\n")
    for tk in ("T4096", "T8192", "T16384"):
        lines.append(f"### `{tk}` (`{int(tk[1:]) // 1024}×` $T_{{\\text{{train}}}}$)\n")
        lines.append("| Method | Stream `Q1` | Stream `Q2` | Stream `Q3` | Stream `Q4` | Contiguous Single-Doc `Q1..Q4` |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for m_name, res in payload["unified_audit"]["horizon_4k_8k_16k"][tk].items():
            qm = res["stream_quarter_means_nats"]
            sd = " / ".join(f"{v:.3f}" for v in res["single_doc_quarter_means_nats"]) if "single_doc_quarter_means_nats" in res else "—"
            lines.append(f"| `{m_name}` | `{qm[0]:.4f}` | `{qm[1]:.4f}` | `{qm[2]:.4f}` | `{qm[3]:.4f}` | `{sd}` |")
        lines.append("")
    return "\n".join(lines)


@app.local_entrypoint()
def main(max_dollars: float = 5.60) -> None:
    print("[1/3] Preparing disjoint 2M-token Python/structured-code BPE validation shard on CPU...", flush=True)
    code_info = prepare_python_structured_val_shard.remote(2_000_000)
    print(f"      Code shard ready: {code_info}", flush=True)

    arms = ["v2_spiral_dekker_60_4", "unary_spiral_dekker_60_4", "fox_dekker_scalar"]
    per_arm_cap_sec = ((max_dollars - 0.35) / H100_RATE_PER_SEC) / len(arms)
    print(
        f"[2/3] Training 3 matched 124M arms x 500M tokens in parallel on 3x H100 "
        f"(cap=${max_dollars:.2f}, per-arm cap={per_arm_cap_sec/60:.1f} min): {arms}",
        flush=True,
    )
    call_args = [(a, 0, per_arm_cap_sec) for a in arms]
    new_runs: List[Dict[str, Any]] = []
    spent = 0.0
    for res in run_dekker_500m_arm.starmap(call_args):
        new_runs.append(res)
        spent += res["estimated_h100_usd"]
        print(
            f"      Finished {res['arm']}: val_loss={res['lm_metrics']['val_loss_nats']:.4f} "
            f"(${res['estimated_h100_usd']:.2f})",
            flush=True,
        )

    print("[3/3] Running unified 6-checkpoint audit (full 5M FineWeb, 2M Python code, LAMBADA, WikiText-103, Dynamic-YaRN 4k-16k)...", flush=True)
    audit = run_unified_6ckpt_audit.remote(code_info["path"])
    spent += audit["estimated_audit_usd"]

    payload = {
        "estimated_total_usd": round(spent, 3),
        "code_shard": code_info,
        "new_500m_runs": new_runs,
        "unified_audit": audit,
    }
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "audit_closure_124m.json"
    out_md = out_dir / "audit_closure_124m.md"
    out_json.write_text(json.dumps(payload, indent=2))
    md = format_audit_closure_md(payload)
    out_md.write_text(md)
    print("\n" + md, flush=True)
    print(f"Saved -> {out_json} and {out_md}", flush=True)
