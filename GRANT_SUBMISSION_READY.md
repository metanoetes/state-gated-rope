# Copy-Paste Compute Grant Application Packet (`metanoetes/state-gated-rope`)

Ready-to-paste plain-text fields for **Prime Intellect Fast Compute Grants** and **Google TPU Research Cloud (TRC)** (formatted without raw LaTeX `$` or backticks inside copy-paste boxes so web portals render cleanly, and strictly below both whitespace and punctuation-split word limits).

---

## 1. Project Title
**Helical State-Gated RoPE: Event-Driven Phase Transport Inside Unmodified FlashAttention-3 (350M & 1.2B Chinchilla Scaling)**

## 2. Repository & Preprint Links
- **GitHub Repository (MIT License):** `https://github.com/metanoetes/state-gated-rope`
- **Compiled Preprint PDF (v0.3.0 Release):** `https://github.com/metanoetes/state-gated-rope/releases/download/v0.3.0/state_gated_rope.pdf`
- **Full Manuscript & Figures:** `https://github.com/metanoetes/state-gated-rope/blob/main/PAPER.md` (`paper/main.tex`)
- **Author Site:** `https://peterwei.org/state-gated-rope`

---

## 3. Short Abstract / Elevator Pitch (≤150 words)

```text
Rotary Position Embeddings (RoPE) advance phase by token index (Φ_m = m·θ) and leave Values unrotated, wasting horizon on redundant spans, failing past T_train, and preventing cancellation of overwritten states. Helical State-Gated RoPE drives phase from a causal role-split EMA or split-depth clock (O(T) TensorCore scan), rotates Values relatively, and embeds 14-bit Dekker bf16 helical damping inside unmodified FlashAttention-3 with O(1) immutable KV state. Across 81 synthetic models and 10.0B FineWeb-Edu tokens (20 matched 124M H100 runs), it beats RoPE across 3 seeds (-0.0332 ± 0.0048 nats, p=0.007), reaches 3.4449 NLL and 58.46 vs. 62.04 WikiText-103 PPL via role-split clocking (25.04 vs. 27.52 Python PPL via split-depth), holds flat perplexity to 16k (16x T_train) beating YaRN, retains 64% to 88% frozen-clock 16k memory (7% FoX, 10% RoPE), and matches 94% to 98% 1.2B GQA H100 speed.
```

---

## 4. Preliminary Results & Technical Readiness (≤250 words)

```text
All PyTorch, Triton, and JAX Pallas SplashAttention ops, tests, pre-registrations, and 350M and 1.2B DDP and TPU FSDP scaling runners are open under MIT:

1. 124M Pretraining & 11-Checkpoint Audit (20 H100 runs, 10.0B tokens, 123.57M to 123.59M params):
- 3-seed paired win: v2_spiral_62_2 beats standard_rope across 3 of 3 seeds (3.4530 ± 0.0016 vs. 3.4861 ± 0.0034 nats, PPL 31.59 vs. 32.66, t = -11.9, p = 0.007).
- 11-arm seed-0 ablations: split_ema2_rolesplit_60_4 reaches #1 FineWeb-Edu NLL (3.4449 on 1.31M; 3.4503 vs. 3.4868 full 5M), #1 WikiText-103 PPL (58.46 vs. 62.04), and 138.0 vs. 164.5 LAMBADA PPL at 453.6k tok/s; split_ema2_unary10 reaches 25.04 vs. 27.52 Python PPL, beating QK gating (3.4847), Dekker FoX (3.4746), and constant-clock fixed_spiral (3.4723).

2. Zero-Shot 16x (1,024 to 16,384) Extrapolation & Frozen-Clock Recall:
- Unprobed 16k NLL holds flat (3.365 to 3.503 stream; 3.361 to 3.500 doc Q4) without rescaling, beating RoPE (6.671, 6.212), Static YaRN (3.568, 3.607), and Dynamic-YaRN (5.109, 4.642).
- With 100% frozen clocks at 16k, split_ema2_rolesplit_60_4 retains 64.1% prose and 88.3% boilerplate untouched facts (unary_60_4: 78.1%), while FoX (7.0%) and fixed_spiral (6.2%) erase >=93% of early memory.

3. Production 350M & 1.2B (1.17B tied) 16:4 GQA Stack Verified:
- Fused W_qkvu (99.71% MLP kept) + 124+4 Dekker bf16 + role-split floor (ε_0 = 0 vault, 0.85 ruler) achieves 0.94x to 0.98x H100 training, 0.97x to 0.98x CUDAGraph decode, and 0.0191-nat 64k precision (481x sharper).
```

---

## 5. Exact Compute Budget Requested

- **Prime Intellect Request (`490` H100 GPU-hours / `~$1,500` on `1×8 H100` node for ~2.5 days):**
  - *Stage 1 (`350M` GQA, 24L, `d=1024`, `H_q=8, H_kv=4` `2:1` GQA, `d_head=128`, `334.68M` tied params, `8B` non-overlapping tokens/arm on `85% FineWeb-Edu + 15% StarCoder Python` code):* 4-arm post-audit GQA factorial (`standard_gqa_rope`, `fox_dekker_gqa`, `split_ema2_linear_gqa`, `helical_gqa_v21`, plus dedicated-cosine `6.2B` IsoFLOP baseline) at $T_{\text{train}} = 4096$ (`~110` H100-hrs).
  - *Stage 2 (`1.2B` / `1.17B` weight-tied, `1.3B`-class `16:4` GQA, 24L, `d=2048`, `H_q=16, H_kv=4`, `d_head=128`, `28B` non-overlapping tokens/arm):* Chinchilla-optimal flagship comparison (`standard_gqa_rope` vs. Stage-1 winning role-split `helical_gqa_v21` / `split_ema2_linear_gqa`, `~380` H100-hrs), evaluated 100% zero-shot out to $T = 65,536$ on RULER (`4k–64k`, unprobed + 100%-frozen-clock readout probe), RepoBench/HumanEval Python tracking, LAMBADA, WikiText-103, HellaSwag, ARC-Easy/Challenge, and PIQA.
- **Google TRC Request (30-day `v5e-64` or `v4-64` slice):**
  - Native JAX/Pallas port (`state_gated_rope/jax_gqa_v21.py`, `train_jax_tpu_scale.py`) implementing `O(log T)` parallel associative & two-level MXU (`128×128`) chunked EMA scans + `shard_map`-partitioned `124+4 = 128` Dekker double-`bf16` Pallas `SplashAttention` for **3-seed Chinchilla replication of Stage-1 `350M` (`8B` tok) and Stage-2 `1.2B` (`28B` tok)** on `85% FineWeb-Edu + 15% StarCoder Python`, releasing all checkpoints, logs, and JAX/PyTorch kernels under MIT license.
