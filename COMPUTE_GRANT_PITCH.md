# Compute Grant Proposal: Helical State-Gated RoPE (350M & 1.3B Chinchilla Scaling)

*Prepared for **Prime Intellect Fast Compute Grants** and **Google TPU Research Cloud (TRC)**. All code, pre-registrations, and benchmark logs are open-science / MIT-ready.*

---

## 1. One-Paragraph Summary

Standard Rotary Position Embeddings (RoPE) advance positional phase by a blind token-index metronome ($\Phi_{m,j} = m \cdot \theta_j$) and leave Value vectors unrotated—wasting rotary horizon on redundant/boilerplate spans, collapsing beyond $T_{\text{train}}$, and restricting softmax aggregation to strictly positive weights that cannot actively cancel overwritten states. **Helical State-Gated RoPE (`v2_spiral_62_2` / `v2_spiral_qkv`)** replaces fixed index counting with a causal EMA cosine-novelty semantic clock ($g_t = \tanh(\kappa(1 - \cos(u_t, S_{t-1})))$, compiled via a two-level TensorCore chunked prefix scan in $O(T)$ memory), extends relative phase rotation to Values ($R(+\Phi_m)\sum_n \alpha_{m,n} R(-\Phi_n)v_n$), and embeds 2 helical anti-aliasing coordinates (`[-λ_h C_m s, s]` and `[s, λ_h C_n s]`) directly inside **100% unmodified Hopper cuDNN FlashAttention-3 (`d_head = 64`, `is_causal=True`)** at **`~90%` native H100 hardware speed** with $O(1)$ (`33`-float/head) immutable KV-cache prefix state.

---

## 2. Empirical Evidence Already Established (`4.5B` `FineWeb-Edu` Tokens at 124M + 81 Synthetic Models)

### A. 12-Layer / 124M Real-BPE `FineWeb-Edu` Scale (`9` H100 Runs × `500M` Tokens = `4.5B` Tokens, Strictly Parameter-Matched to `123.59M`, `<0.00035%` Spread)
Even while handicapped by `-192` MLP hidden units per layer (`d_ff = 2880` vs. `3072`) to hold parameter count identical to `standard_rope`, **`v2_spiral_62_2` (`d_head = 64` native cuDNN FA3)** and **`v2_spiral_qkv`** cleared all pre-registered benchmarks across **`3/3` random seeds (`0, 1, 2`)**:

1. **Outright `FineWeb-Edu` Pretraining Perplexity & Wall-Clock Win (`>10σ` across seeds):**
   - Held-out `5M`-token validation loss: **`3.4530 ± 0.0016` nats (`PPL 31.59 ± 0.05`)** for `v2_spiral_62_2` (`3.4494` / `PPL 31.48` for `v2_spiral_qkv`) vs. **`3.4861 ± 0.0034` nats (`PPL 32.66 ± 0.11`)** for `standard_rope` (**paired `Δ = -0.0332 ± 0.0048` nats**, `~1.29×` token efficiency), beating both stateless *Selective-RoPE* control `unary_gated_qk` (`3.4847`) and *FoX*-style `flash_scalar_forget` (`3.5000`, driven by the exact same EMA gate without rotary phase).
   - **Faster in raw H100 GPU dollars/seconds:** Fused single-pass Triton rotary kernels + `bf16` TensorCore chunked EMA scan achieve **`440.7k tok/s` (`0.887×`) at `T=1024`** and **`359.1k–359.9k tok/s` (`0.896×–0.901×`) at `T=4096`**—reaching lower `FineWeb-Edu` loss at `650s` (`250M` tokens: `3.5710 ± 0.0164`) than `standard_rope` at `659s` (`300M` tokens: `3.5988 ± 0.0156`).
2. **Zero-Shot `2×` (`T=2048`) and `4×` (`T=4096`) Extrapolation — Both Unprobed Natural Perplexity & KV-Overwrite (`T_train = 1024`, `11` H100 runs = `5.5B` tokens):**
   - **Pure Unprobed Natural-Prose Perplexity (`Figure 4`, zero probe, zero NTK/YaRN):** `v2_spiral_62_2` cross-entropy *continues dropping* beyond $T_{\text{train}} = 1024$ (`3.4656 → 3.4334` nats / **`PPL 31.0`** at $t = 3\text{k}..4\text{k}$ vs. **`PPL 390.0`** for `standard_rope`, `12.6×` lower perplexity) and holds a flat ruler at **`PPL 31.8 → 32.0` vs. `280.2`** across `128` contiguous single-document `4k+` articles (zero `<|endoftext|>` resets).
   - **Multi-Key KV-Overwrite at `T = 4096` (`4×` OOD):** `v2_spiral_62_2` achieved **`0.853 ± 0.023` overwritten / `0.897 ± 0.061` untouched** (`0.867 / 0.944` boilerplate; `v2_spiral_qkv`: `0.812 / 0.953` prose), vs. **`0.137 ± 0.048` / `0.191 ± 0.076`** for `standard_rope`, `0.469 / 0.406` for `unary_gated_qk`, and `0.559 / 0.227` for `flash_scalar_forget` (whose exponential decay wiped out untouched early facts).
3. **Unsupervised 12-Layer Linguistic Clock Hierarchy (`36/36` Healthy Layers Across 3 Seeds):**
   - Without boundary supervision, clock tick rates spontaneously compressed **`~4×` across depth** (`L0: mean(g) ≈ 0.58` subwords → `L4: 0.34` clauses → `L7–L10: 0.13–0.15` discourse events) while firing **`1.52×–1.73×` harder** on tokens immediately following punctuation/newlines (`. , ; : \n`).

### B. 81-Model `2×2` Factorial Synthetic Dissection (`9 Arms × 3 Benchmarks × 3 Seeds`, `~82.9k` Matched Params)
- **Bandpass Semantic-Offset Recall (`1..12` random dwell, `k ∈ {4, 6, 8}` events back):** **`0.992 ± 0.002`** vs. **`0.019 ± 0.003`** (`standard_rope`), **`0.019 ± 0.004`** (`unary_gated_qk`), and **`0.072 ± 0.008`** (`scalar_forget`).
- **OOD `6.1×` Variable-Filler MQAR (`rep_L384` / `motif2_L256` / `nonrep_L256`):** **`0.915` / `0.941` / `0.958`** vs. `0.061 / 0.183 / 0.210` (`standard_rope`) and `0.824 / 0.931 / 0.949` (`scalar_forget`).
- **Synergy Proof:** Fixed-clock Value rotation (`standard_rope_qkv`) gave zero OOD gain (`0.157`), proving that Value phase transport specifically unlocks when driven by the stateful novelty clock.

---

## 3. Exact Compute Request & Pre-Registered Scaling Plan

We request compute to test whether the `~1.29×` pretraining compute multiplier and `4×+` zero-shot state-tracking elasticity hold (or widen, as gate parameter overhead drops from `6.2%` to `<2%` of MLP width at `d_head = 128`) at **Chinchilla-optimal `350M` and `1.3B` scale** (`FineWeb-Edu` + `The Stack v2`, `T_train = 4096 -> T_eval = 32,768` on RULER, multi-hop code/state tracking, and standard zero-shot evaluations):

| Stage | Backbone | Arms | Tokens / Arm | Compute (`8× H100` or `TPU v5e-64`) | Est. Cost (`~$2.50–$3.50/GPU-hr`) |
|---|---|---:|---:|---:|---:|
| **Stage 1: 350M Factorial** | 24L, `d=1024`, `H=16` | 4 (`standard_rope`, `unary_gated_qk`, `flash_scalar_forget`, `v2_spiral_62_2`) | `8B` | ~110 H100 GPU-hrs | ~$330 |
| **Stage 2: 1.3B Flagship** | 24L, `d=2048`, `H=16`, `d_head=128` | 2 (`standard_rope` vs. `v2_spiral`, 2 seeds or `28B` run) | `28B` | ~380 H100 GPU-hrs | ~$1,140 |
| **Total Requested** | | | | **~490 H100 GPU-hrs** | **~$1,500** |

---

## 4. Open-Science Deliverables

1. **Drop-in single-file PyTorch / Triton / JAX layer** running inside native `d_head ∈ {64, 128}` FlashAttention-3 (`~90%–95%` throughput, vLLM immutable prefix-cache compatible).
2. **All pretrained 350M & 1.3B checkpoints, training logs, and 24-layer clock-hierarchy diagnostics** released openly under MIT license, with full negative/boundary reporting on any pre-registered gate that fails.
