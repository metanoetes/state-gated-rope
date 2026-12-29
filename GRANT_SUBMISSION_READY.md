# Copy-Paste Compute Grant Application Packet (`metanoetes/state-gated-rope`)

Ready-to-paste plain-text fields for **Prime Intellect Fast Compute Grants** and **Google TPU Research Cloud (TRC)** (formatted without raw LaTeX `$` or backticks inside copy-paste boxes so web portals render cleanly, and strictly below both whitespace and punctuation-split / regex `\w+` word limits).

---

## 1. Project Title
**Helical State-Gated RoPE: Event-Driven Phase Transport Inside Unmodified FlashAttention-3 (350M & 1.2B Chinchilla Scaling)**

## 2. Repository & Preprint Links
- **GitHub Repository (MIT License):** `https://github.com/metanoetes/state-gated-rope`
- **Compiled Preprint PDF (`v0.6.7`):** `https://github.com/metanoetes/state-gated-rope/blob/main/paper/state_gated_rope.pdf`
- **Full Manuscript & Figures:** `https://github.com/metanoetes/state-gated-rope/blob/main/PAPER.md` (`paper/main.tex`)
- **Author Site:** `https://peterwei.org/state-gated-rope`

---

## 3. Short Abstract / Elevator Pitch (≤150 words)

```text
Rotary Position Embeddings advance phase uniformly by token index and degrade past training length. Helical State Gated RoPE drives phase from causal EMA and split depth clocks, embeds 14 bit Dekker damping inside unmodified FlashAttention with immutable KV caches, and uses role split vault and ruler heads. Across 81 synthetic models, 28 matched 124M FineWeb runs, a 127M prose code GQA pilot, and 9 Mimi speech LMs (21B tokens), a four cell ablation shows static clocks collapse on 16k untouched recall (15% to 16%) and counterfactual facts (0.002), while dynamic QK clocks reach 88% to 93% recall, +0.18 nats bigram gain, and neutral calibrated 16k accuracy of 80% side / 63% both way (vs 34%/5% Static QK, 40%/11% FoX). Direct 12x12 attention audits isolate deep shadow vaults for 350M scaling. Speech clocks suppress 91% of noisy pauses; untrained 1.2B GQA hits 94% to 98% speed.
```

---

## 4. Preliminary Results & Technical Readiness (≤250 words)

```text
PyTorch, Triton, and JAX Pallas kernels, tests, and DDP/TPU runners are MIT open source.

1. 124M Ablations & Causal Audits (16B tokens):
Across 28 matched 124M FineWeb runs, dynamic role split clocks beat equal token RoPE across 3 seeds (3.45 vs 3.49). In a four cell ablation adding train calibrated Static QK (496k tok/s), both Static+V and Static QK collapse on 16k untouched recall (16% and 15%) and trail 2k on distant bigrams, while Adaptive QK hits 91%/88% prose and 93%/91% boilerplate recall, +0.18 nats bigram gain (+0.08 over 2k), and neutral calibrated 16k accuracy of 80% side / 63% both way (vs 34%/5% Static QK, p=5e-23; two entity swaps bound this gain to lexical presence). Frozen QK perturbations prove distant Value phase noise destroys recall (+0.11 to -0.03). Direct 12x12 attention audits show query sharpening cuts vault interference 7.3x (-0.044 to -0.006) while exposing unfloored deep linear heads causing 81% of remaining interference, motivating deep floors and 4k pretraining at 350M.

2. Code, Speech, & 1.2B Systems:
127M prose Python GQA beats RoPE everywhere (3.37 vs 3.41). OLMo2 1B surgery proves from scratch training is needed. Mimi speech clocks beat RoPE (3.74 vs 3.77 ID; 3.76 vs 4.20 16k), CD RoPE, and FoX with 91% noisy pause suppression. Untrained 1.2B GQA hits 94% to 98% train, 97% to 98% decode, 0.026 64k error.
```

---

## 5. Exact Compute Budget Requested

- **Prime Intellect Request (`490` H100 GPU-hours / `~$1,500` on `1×8 H100` node for ~2.5 days):**
  - *Stage 1 (`350M` GQA, 24L, `d=1024`, `H_q=8, H_kv=4` `2:1` GQA, `d_head=128`, `334.68M` tied params, `8B` non-overlapping tokens/arm = `~24 tok/param` Chinchilla scale on `85% FineWeb-Edu + 15% StarCoder Python` code):* 4-arm pre-registered GQA factorial (`standard_gqa_rope`, `fox_dekker_gqa`, `split_ema2_linear_gqa`, `helical_gqa_v21`, plus dedicated-cosine `6.2B` IsoFLOP baseline, train-calibrated `static_hetero_qk_gqa`, and optional post-preregistration `irope_3to1_gqa` / consult-sink controls) at $T_{\text{train}} = 4096$ (`~110` H100-hrs).
  - *Stage 2 (`1.2B` / `1.17B` weight-tied, `1.3B`-class `16:4` GQA, 24L, `d=2048`, `H_q=16, H_kv=4`, `d_head=128`, `28B` non-overlapping tokens/arm = `~24 tok/param`):* Chinchilla-optimal flagship comparison (`standard_gqa_rope` vs. Stage-1 winning role-split `helical_gqa_v21` / `split_ema2_linear_gqa`, `~380` H100-hrs), evaluated 100% zero-shot out to $T = 65,536$ on RULER (`4k–64k`), unadapted all-target `4k–64k` distant-prefix utilization and counterfactual distant-fact recall, RepoBench/HumanEval Python tracking, LAMBADA, WikiText-103, HellaSwag, ARC-Easy/Challenge, and PIQA.
- **Google TRC Request (30-day `v5e-64` or `v4-64` slice):**
  - Native JAX/Pallas port (`state_gated_rope/jax_gqa_v21.py`, `train_jax_tpu_scale.py`, including `irope_3to1_gqa`) implementing `O(log T)` parallel associative & two-level MXU (`128×128`) chunked EMA scans + `shard_map`-partitioned `124+4 = 128` Dekker double-`bf16` Pallas `SplashAttention` for **3-seed Chinchilla replication of Stage-1 `350M` (`8B` tok) and Stage-2 `1.2B` (`28B` tok)** on `85% FineWeb-Edu + 15% StarCoder Python`, releasing all checkpoints, logs, and JAX/PyTorch kernels under MIT license.
