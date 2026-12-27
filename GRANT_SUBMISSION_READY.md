# Copy-Paste Compute Grant Application Packet (`metanoetes/state-gated-rope`)

Ready-to-paste plain-text fields for **Prime Intellect Fast Compute Grants** and **Google TPU Research Cloud (TRC)** (formatted without raw LaTeX `$` or backticks inside copy-paste boxes so web portals render cleanly, and strictly below both whitespace and punctuation-split / regex `\w+` word limits).

---

## 1. Project Title
**Helical State-Gated RoPE: Event-Driven Phase Transport Inside Unmodified FlashAttention-3 (350M & 1.2B Chinchilla Scaling)**

## 2. Repository & Preprint Links
- **GitHub Repository (MIT License):** `https://github.com/metanoetes/state-gated-rope`
- **Compiled Preprint PDF (v0.6.0 Release):** `https://github.com/metanoetes/state-gated-rope/releases/download/v0.6.0/state_gated_rope.pdf`
- **Full Manuscript & Figures:** `https://github.com/metanoetes/state-gated-rope/blob/main/PAPER.md` (`paper/main.tex`)
- **Author Site:** `https://peterwei.org/state-gated-rope`

---

## 3. Short Abstract / Elevator Pitch (≤150 words)

```text
Rotary Position Embeddings advance phase by token index and leave Values unrotated, degrading past training length and blocking cancellation of overwritten states. Helical State Gated RoPE drives phase from causal EMA or split depth clocks, rotates Values relatively, and embeds Dekker bf16 helical damping inside unmodified FlashAttention with immutable streaming KV caches. Across 81 synthetic models, 23 matched 124M FineWeb runs, a 127M mixed prose plus code GQA pilot, and 9 matched 125M Mimi speech LMs (18B tokens total), it beats RoPE across 3 text seeds, outperforms global RoPE NoPE and causal CD RoPE, holds flat perplexity across 64 disjoint 16k documents vs Static YaRN, leads streaming 16k recall (56% to 78% vs 7% FoX, 10% RoPE), freezes 98% of speech noise ticks, and hits 94% to 98% untrained 1.2B GQA speed. OLMo 2 1B surgery confirms from scratch pretraining is necessary.
```

---

## 4. Preliminary Results & Technical Readiness (≤250 words)

```text
PyTorch, Triton, and JAX Pallas SplashAttention kernels, tests, preregistrations, and 350M/1.2B DDP and TPU FSDP runners are open under MIT.

1. Text, Code & Retrofit Boundary (13.5B tokens, matched params):
Across 23 H100 124M FineWeb runs, 3 seed wins beat RoPE (3.49): EMA and role split hit 3.45 (p<0.01, p<0.002; WikiText 59 vs 62; LAMBADA 143 vs 165), beating RoPE NoPE, FoX, and fixed helix. On 127M GQA 85/15 prose Python, locked split depth beats RoPE everywhere (3.37 vs 3.41, 3.15 vs 3.25 indent, 80%/91% frozen 16k prose; opt in Jacobian hits 3.370, 16.5% LAMBADA). OLMo 2 1B surgery hits RoPE lock in, proving from scratch pretraining necessary.

2. Zero Shot 16x Extrapolation & Streaming Recall:
Across 64 disjoint 16k docs, unprobed Q4 NLL holds flat (3.44 to 3.55), beating RoPE (6.42), RoPE NoPE (6.33), Dynamic YaRN (4.85), and Static YaRN (3.74). Nonstreaming Static YaRN leads simple recall (95% to 98%); helical clocks lead streaming caches (56% to 78% untouched vs 7% FoX, 10% RoPE).

3. Mimi Speech (9 arms, 4.5B tokens) & 1.2B Bench:
Split depth audio beats RoPE (3.74 vs 3.77 ID; 3.76 vs 4.20 16k), CD RoPE, and FoX, freezing 98% of noise ticks (1.01x vs 4.60x FoX). Untrained 1.2B GQA hits 94% to 98% training, 97% to 98% decode, and 0.019 nat 64k precision.
```

---

## 5. Exact Compute Budget Requested

- **Prime Intellect Request (`490` H100 GPU-hours / `~$1,500` on `1×8 H100` node for ~2.5 days):**
  - *Stage 1 (`350M` GQA, 24L, `d=1024`, `H_q=8, H_kv=4` `2:1` GQA, `d_head=128`, `334.68M` tied params, `8B` non-overlapping tokens/arm = `~24 tok/param` Chinchilla scale on `85% FineWeb-Edu + 15% StarCoder Python` code):* 4-arm pre-registered GQA factorial (`standard_gqa_rope`, `fox_dekker_gqa`, `split_ema2_linear_gqa`, `helical_gqa_v21`, plus dedicated-cosine `6.2B` IsoFLOP baseline and optional post-preregistration `irope_3to1_gqa` / `linear_gqa_v21` companion controls) at $T_{\text{train}} = 4096$ (`~110` H100-hrs).
  - *Stage 2 (`1.2B` / `1.17B` weight-tied, `1.3B`-class `16:4` GQA, 24L, `d=2048`, `H_q=16, H_kv=4`, `d_head=128`, `28B` non-overlapping tokens/arm = `~24 tok/param`):* Chinchilla-optimal flagship comparison (`standard_gqa_rope` vs. Stage-1 winning role-split `helical_gqa_v21` / `split_ema2_linear_gqa`, `~380` H100-hrs), evaluated 100% zero-shot out to $T = 65,536$ on RULER (`4k–64k`, unprobed + 100%-frozen-clock readout probe with `mean_clock_activation_drift` tracking, including Static YaRN & `iRoPE` comparisons), RepoBench/HumanEval Python tracking, LAMBADA, WikiText-103, HellaSwag, ARC-Easy/Challenge, and PIQA.
- **Google TRC Request (30-day `v5e-64` or `v4-64` slice):**
  - Native JAX/Pallas port (`state_gated_rope/jax_gqa_v21.py`, `train_jax_tpu_scale.py`, including `irope_3to1_gqa`) implementing `O(log T)` parallel associative & two-level MXU (`128×128`) chunked EMA scans + `shard_map`-partitioned `124+4 = 128` Dekker double-`bf16` Pallas `SplashAttention` for **3-seed Chinchilla replication of Stage-1 `350M` (`8B` tok) and Stage-2 `1.2B` (`28B` tok)** on `85% FineWeb-Edu + 15% StarCoder Python`, releasing all checkpoints, logs, and JAX/PyTorch kernels under MIT license.
