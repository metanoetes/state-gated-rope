# Compute Grant Proposal: Helical State-Gated RoPE (350M & 1.3B Chinchilla Scaling)

*Prepared for **Prime Intellect Fast Compute Grants** and **Google TPU Research Cloud (TRC)**. All code, pre-registrations, and benchmark logs are open-science / MIT-ready.*

---

## 1. One-Paragraph Summary

Standard Rotary Position Embeddings (RoPE) advance positional phase by a blind token-index metronome ($\Phi_{m,j} = m \cdot \theta_j$) and leave Value vectors unrotated—wasting rotary horizon on redundant/boilerplate spans, collapsing beyond $T_{\text{train}}$, and restricting softmax aggregation to strictly positive weights that cannot actively cancel overwritten states. **Helical State-Gated RoPE (`v2_spiral_62_2` / `v2_spiral_qkv`)** replaces fixed index counting with a causal EMA cosine-novelty semantic clock ($g_t = \tanh(\kappa(1 - \cos(u_t, S_{t-1})))$, compiled via a two-level TensorCore chunked prefix scan in $O(T)$ memory), extends relative phase rotation to Values ($R(+\Phi_m)\sum_n \alpha_{m,n} R(-\Phi_n)v_n$), and embeds 2 helical anti-aliasing coordinates (`[-λ_h C_m s, s]` and `[s, λ_h C_n s]`) directly inside **100% unmodified Hopper cuDNN FlashAttention-3 (`d_head = 64`, `is_causal=True`)** at **`~90%` native H100 hardware speed** with $O(1)$ (`33`-float/head) immutable KV-cache prefix state.

---

## 2. Empirical Evidence Already Established (`7.5B` `FineWeb-Edu` Tokens Across 15 H100 Runs at 124M + 81 Synthetic Models)

### A. 12-Layer / 124M Real-BPE `FineWeb-Edu` Scale (`15` H100 Runs × `500M` Tokens = `7.5B` Tokens, Strictly Parameter-Matched to `123.59M`, `<0.00035%` Spread)
Even while handicapped by `-192` MLP hidden units per layer (`d_ff = 2880` vs. `3072`) to hold parameter count identical to `standard_rope`, **`v2_spiral_62_2` (`d_head = 64` native cuDNN FA3)** and **`v2_spiral_qkv`** cleared all pre-registered benchmarks across **`3/3` random seeds (`0, 1, 2`)** plus full Reviewer-#2 component, downstream-NLP, and `16×` extrapolation controls:

1. **Outright Pretraining Perplexity, Downstream NLP Transfer, & Wall-Clock Win (`t = -11.9, p = 0.007` across 3 seeds):**
   - Held-out `FineWeb-Edu` validation loss: **`3.4530 ± 0.0016` nats (`PPL 31.59 ± 0.05`)** for `v2_spiral_62_2` (full `5.0M` shard: `3.4544–3.4577` across `unary_spiral_dekker_60_4`, `v2_spiral_62_2`, and `v2_spiral_dekker_60_4`) vs. **`3.4861 ± 0.0034` nats (`PPL 32.66 ± 0.11`, full `5.0M`: `3.4868`)** for `standard_rope` (**paired `Δ = -0.0332 ± 0.0048` nats**, `t = -11.9, p = 0.007`, `~1.29×` token efficiency), beating Q/K-only `unary_gated_qk` (`3.4847`), authentic unclamped 14-bit Dekker *FoX* (`fox_dekker_scalar`, `3.4746` full `5M`), and constant-clock `fixed_spiral_62_2` ($g_t \equiv 1$, `3.4723` full `5M`).
   - **Zero-Shot Downstream NLP (`WikiText-103` & `LAMBADA`, pure unprobed checkpoints):** `v2_spiral_62_2` beats `standard_rope` by **`-0.0548` nats on `WikiText-103` test (`PPL 58.73` vs. `62.04`)** and **`-16.1%` target PPL on `LAMBADA` (`137.98` vs. `164.55`, `18.34%` vs. `17.89%` acc)**, whereas constant-clock `fixed_spiral_62_2` yields zero `LAMBADA` gain (`PPL 165.38`).
   - **Faster in raw H100 GPU dollars/seconds & `1.3B` GQA Engine Already Benchmarked:** Fused `124M` Triton kernels achieve **`440.7k–455.2k tok/s` (`0.89×–0.92×`) at `T=1024`** and **`359.1k–372.1k tok/s` (`0.90×–0.93×`) at `T=4096`** (reaching lower `FineWeb-Edu` training loss at `650s` / `250M` tokens `3.5710 ± 0.0201` than `standard_rope` at `659s` / `300M` tokens `3.5988 ± 0.0191`), and our **production `1.3B` `16:4` GQA (`d_head = 128`) `v2.1` engine** (`state_gated_rope/gqa_v21.py`, `99.71%` MLP kept) is **already verified on H100 80GB at `0.939× / 0.951× / 0.980×` compiled training throughput (`T = 1k / 4k / 16k`), `0.968× / 0.981×` `CUDAGraph` `T = 1` decode parity (`B = 1 / 32`), and `0.0191`-nat helical precision at `T = 65,536` (`64k` tokens, `481×` sharper than single-`bf16`)**.
2. **Zero-Shot `4×` (`4,096`), `8×` (`8,192`), and `16×` (`16,384`) Extrapolation vs. `Dynamic-NTK` & `YaRN` (`T_train = 1024`):**
   - **Pure Unprobed Natural-Prose Perplexity (`4k → 8k → 16k`, zero probe, zero rescaling):** `v2_spiral_62_2` cross-entropy stays flat all the way out to **`T = 16,384` (`16×` trained length: `3.3910` nats / `PPL 29.7` at `12k..16k` stream; `3.397` nats across contiguous `16k+` single documents)**, beating `standard_rope` (`PPL 789`), `Dynamic-NTK` (`PPL 359`), and **`standard_rope + YaRN` (`3.568` stream / `3.607` single-doc, `-0.18` to `-0.21` nats / `~6.5` PPL points advantage at `16k`)** across every quarter at `4k`, `8k`, and `16k`.
   - **Multi-Key KV-Overwrite at `T = 4096` (`4×` OOD):** `v2_spiral_62_2` achieved **`0.853 ± 0.023` overwritten / `0.897 ± 0.061` untouched** (`0.961` `s0`; `0.867 / 0.944` boilerplate), vs. **`0.137 ± 0.048` / `0.191 ± 0.076`** for `standard_rope`, `0.559 / 0.227` for `flash_scalar_forget`, and `0.906 / 0.082` for constant-clock `fixed_spiral_62_2` (whose blind per-token decay wiped out `91.8%` of untouched early facts).
3. **Unsupervised 12-Layer Linguistic Clock Hierarchy (`36/36` Healthy Layers Across 3 Seeds):**
   - Without boundary supervision, clock tick rates spontaneously compressed **`~4×` across depth** (`L0: mean(g) ≈ 0.58` subwords → `L4: 0.34` clauses → `L7–L10: 0.13–0.15` discourse events) while firing **`1.52×–1.73×` harder** on tokens immediately following punctuation/newlines (`. , ; : \n`).

### B. 81-Model `2×2` Factorial Synthetic Dissection (`9 Arms × 3 Benchmarks × 3 Seeds`, `~82.9k` Matched Params)
- **Bandpass Semantic-Offset Recall (`1..12` random dwell, `k ∈ {4, 6, 8}` events back):** **`0.992 ± 0.003`** vs. **`0.019 ± 0.004`** (`standard_rope`), **`0.020 ± 0.005`** (`unary_gated_qk`), and **`0.072 ± 0.010`** (`scalar_forget`).
- **OOD `6.1×` Variable-Filler MQAR (`rep_L384` / `motif2_L256` / `nonrep_L256`):** **`0.915` / `0.941` / `0.958`** vs. `0.061 / 0.183 / 0.210` (`standard_rope`) and `0.824 / 0.931 / 0.949` (`scalar_forget`).
- **Synergy Proof:** Fixed-clock Value rotation (`standard_rope_qkv`) gave zero OOD gain (`0.157`), proving that Value phase transport specifically unlocks when driven by the stateful novelty clock.

---

## 3. Exact Compute Request & Pre-Registered Scaling Plan

We request compute to test whether the `~1.29×` pretraining compute multiplier and `4×+` zero-shot state-tracking elasticity hold (or widen, as gate parameter overhead drops from `6.2%` to `<2%` of MLP width at `d_head = 128`) at **Chinchilla-optimal `350M` and `1.3B` scale** (`FineWeb-Edu` + `The Stack v2`, `T_train = 4096 -> T_eval = 32,768` on RULER, multi-hop code/state tracking, and standard zero-shot evaluations):

| Stage | Backbone | Arms | Tokens / Arm | Compute (`8× H100` or `TPU v5e-64`) | Est. Cost (`~$2.50–$3.50/GPU-hr`) |
|---|---|---:|---:|---:|---:|
| **Stage 1: 350M GQA Factorial** | 24L, `d=1024`, `d_head=128` | 4 (`standard_gqa_rope`, `fox_dekker_gqa`, `unary_spiral_gqa_dekker`, `helical_gqa_v21` + `6.2B` IsoFLOP baseline) | `8B` (`85%` FineWeb + `15%` Code) | ~110 H100 GPU-hrs | ~$330 |
| **Stage 2: 1.3B GQA Flagship** | 24L, `d=2048`, `H_q=16, H_kv=4`, `d_head=128` | 2 (`standard_gqa_rope` vs. Stage-1 winning `helical_gqa_v21`) | `28B` | ~380 H100 GPU-hrs | ~$1,140 |
| **Total Requested** | | | | **~490 H100 GPU-hrs** | **~$1,500** |

---

## 4. Open-Science Deliverables

1. **Drop-in single-file PyTorch / Triton / JAX layer** running inside native `d_head ∈ {64, 128}` FlashAttention-3 (`~90%–95%` throughput, vLLM immutable prefix-cache compatible).
2. **All pretrained 350M & 1.3B checkpoints, training logs, and 24-layer clock-hierarchy diagnostics** released openly under MIT license, with full negative/boundary reporting on any pre-registered gate that fails.
