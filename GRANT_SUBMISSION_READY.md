# Copy-Paste Compute Grant Application Packet (`metanoetes/state-gated-rope`)

Ready-to-paste plain-text fields for **Prime Intellect Fast Compute Grants** and **Google TPU Research Cloud (TRC)** (formatted without raw LaTeX `$` or backticks inside copy-paste boxes so web portals render cleanly, and strictly below both whitespace and punctuation-split / regex `\w+` word limits).

---

## 1. Project Title
**Helical State-Gated RoPE: Event-Driven Phase Transport Inside Unmodified FlashAttention-3 (350M & 1.2B Chinchilla Scaling)**

## 2. Repository & Preprint Links
- **GitHub Repository (MIT License):** `https://github.com/metanoetes/state-gated-rope`
- **Compiled Preprint PDF (v0.4.0 Release):** `https://github.com/metanoetes/state-gated-rope/releases/download/v0.4.0/state_gated_rope.pdf`
- **Full Manuscript & Figures:** `https://github.com/metanoetes/state-gated-rope/blob/main/PAPER.md` (`paper/main.tex`)
- **Author Site:** `https://peterwei.org/state-gated-rope`

---

## 3. Short Abstract / Elevator Pitch (≤150 words)

```text
Rotary Position Embeddings advance phase by token index and leave Values unrotated, degrading past training length and blocking cancellation of overwritten states. Helical State Gated RoPE drives phase via causal EMA or split depth clocks, rotates Values relatively, and embeds Dekker bf16 helical damping inside unmodified FlashAttention with immutable streaming KV caches. Across 81 synthetic models and 23 matched 124M FineWeb runs (11.5B tokens, 4 tok/param), it beats RoPE across 3 seeds (p=0.007 EMA; p=0.0013 role split), beats global RoPE NoPE interleaving, and holds flat perplexity across 64 disjoint 16k documents (3.44–3.55 vs 3.74 Static YaRN, 6.33 RoPE NoPE). Nonstreaming oracle Static YaRN leads simple 16k recall for known length (95%–98%, higher LM loss), while top helical clocks lead streaming caches (56%–78% untouched vs 7% FoX, 10% RoPE) at 94%–98% untrained 1.2B GQA speed.
```

---

## 4. Preliminary Results & Technical Readiness (≤250 words)

```text
All PyTorch, Triton, and JAX Pallas SplashAttention kernels, tests, preregistrations, and 350M/1.2B DDP and TPU FSDP runners open under MIT.

1. 124M Pretraining (4 tok/param; 23 H100 runs, 11.5B FineWeb tokens, matched params):
Three seed wins beat RoPE (3.486 nats): full EMA hits 3.453 (p=0.007) and role split hits 3.447 (p=0.0013; 5M shard 3.453; WikiText 59.1 vs 62.0; LAMBADA 143 vs 165). Eight helical arms beat QK gating (3.485), global 3:1 RoPE NoPE (3.493), FoX (3.475), and fixed helix (3.472). On prose alone, no arm dominates every axis: linear unary helix is balanced (26.7 Python PPL, 78% 16k prose), split depth leads Python (25.0 vs 27.5 RoPE), and role split shows prose only Python variance (28.4), motivating Stage 1 350M arbitration on 85% prose + 15% code.

2. Zero Shot 16x Extrapolation (64 Disjoint 16k Docs) & Frozen Clock Recall:
Unprobed 16k single doc Q4 NLL holds flat (3.44–3.55 with causal vault scaling), beating RoPE (6.42), global RoPE NoPE (6.33), Dynamic YaRN (4.85), and Static YaRN (3.74). Nonstreaming oracle Static YaRN leads simple 16k recall (95%–98%). On streaming caches, top helical clocks retain 56%–78% untouched prose vs FoX (7%), RoPE (10%), global RoPE NoPE (11%), and Dynamic YaRN (45% overwrite collapse).

3. Untrained 1.2B GQA Bench: 94%–98% H100 training, 97%–98% decode, 0.019 nat 64k precision.
```

---

## 5. Exact Compute Budget Requested

- **Prime Intellect Request (`490` H100 GPU-hours / `~$1,500` on `1×8 H100` node for ~2.5 days):**
  - *Stage 1 (`350M` GQA, 24L, `d=1024`, `H_q=8, H_kv=4` `2:1` GQA, `d_head=128`, `334.68M` tied params, `8B` non-overlapping tokens/arm = `~24 tok/param` Chinchilla scale on `85% FineWeb-Edu + 15% StarCoder Python` code):* 4-arm pre-registered GQA factorial (`standard_gqa_rope`, `fox_dekker_gqa`, `split_ema2_linear_gqa`, `helical_gqa_v21`, plus dedicated-cosine `6.2B` IsoFLOP baseline and optional post-preregistration `irope_3to1_gqa` / `linear_gqa_v21` companion controls) at $T_{\text{train}} = 4096$ (`~110` H100-hrs).
  - *Stage 2 (`1.2B` / `1.17B` weight-tied, `1.3B`-class `16:4` GQA, 24L, `d=2048`, `H_q=16, H_kv=4`, `d_head=128`, `28B` non-overlapping tokens/arm = `~24 tok/param`):* Chinchilla-optimal flagship comparison (`standard_gqa_rope` vs. Stage-1 winning role-split `helical_gqa_v21` / `split_ema2_linear_gqa`, `~380` H100-hrs), evaluated 100% zero-shot out to $T = 65,536$ on RULER (`4k–64k`, unprobed + 100%-frozen-clock readout probe with `mean_clock_activation_drift` tracking, including Static YaRN & `iRoPE` comparisons), RepoBench/HumanEval Python tracking, LAMBADA, WikiText-103, HellaSwag, ARC-Easy/Challenge, and PIQA.
- **Google TRC Request (30-day `v5e-64` or `v4-64` slice):**
  - Native JAX/Pallas port (`state_gated_rope/jax_gqa_v21.py`, `train_jax_tpu_scale.py`, including `irope_3to1_gqa`) implementing `O(log T)` parallel associative & two-level MXU (`128×128`) chunked EMA scans + `shard_map`-partitioned `124+4 = 128` Dekker double-`bf16` Pallas `SplashAttention` for **3-seed Chinchilla replication of Stage-1 `350M` (`8B` tok) and Stage-2 `1.2B` (`28B` tok)** on `85% FineWeb-Edu + 15% StarCoder Python`, releasing all checkpoints, logs, and JAX/PyTorch kernels under MIT license.
