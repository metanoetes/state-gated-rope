# Compute Grant Proposal: State-Gated RoPE (350M & 1.3B Chinchilla Scaling)

*Prepared for **Prime Intellect Fast Compute Grants** and **Google TPU Research Cloud (TRC)**. All code, pre-registrations, and checkpoints are MIT-licensed / open-science.*

---

## 1. One-Paragraph Summary

Standard Rotary Position Embeddings (RoPE) advance positional phase by a rigid token-index metronome ($\Phi_{m,j} = m \cdot \theta_j$) and leave Value vectors unrotated—wasting rotary horizon on redundant/boilerplate spans and restricting softmax aggregation to strictly positive weights that cannot actively cancel overwritten states. **State-Gated RoPE** replaces fixed index counting with a sequence-self-relational semantic odometer ($g_t = \tanh(\kappa(1 - \cos(u_t, S_{t-1})))$, where $S_t = \gamma S_{t-1} + (1-\gamma)u_t$ compiles into an $O(\log T)$ associative prefix scan or two-level BLAS chunk scan), rotates Q, K, and Values ($R(+\Phi_m)\sum_n \alpha_{m,n} R(-\Phi_n)v_n$), and adds 2-channel spiral anti-aliasing—executing **100% inside unmodified `is_causal=True` FlashAttention** (`attn_mask=None`) with $O(1)$ inference state per head.

---

## 2. Empirical Evidence Already Established (81 Pre-Registered, Parameter-Matched Models)

Across **81 parameter-matched causal Transformers** (`82,880–82,912` params, `<0.04%` spread, 9 factorial arms × 3 benchmarks × 3 seeds, pitting our promoted **`v2_spiral_qkv`** against `standard_rope`, fixed-clock *VO-RoPE/RoVE* `standard_rope_qkv`, stateless *Selective-RoPE*-style `unary_gated_qk`, and *FoX*-style `scalar_forget` driven by the exact same gate):

1. **Dominates every baseline across all 3 benchmarks simultaneously (`3/3` seeds):**
   - **Bandpass Semantic-Offset Recall (OOD `1..12` variable dwell, `k ∈ {4, 6, 8}` transitions back):** `v2_spiral_qkv` achieves **`0.992 ± 0.002`** vs. **`0.019 ± 0.003`** (`standard_rope`), **`0.019 ± 0.004`** (stateless `unary_gated_qk`), and **`0.072 ± 0.008`** (monotonic `scalar_forget` — **`+0.920`**).
   - **Variable-Filler Associative Recall (OOD `6.1×` length extrapolation):** `v2_spiral_qkv` achieves **`0.915 ± 0.002`** on `rep_L384` (vs. `0.061` `standard_rope`, `0.255` `unary_gated_qk`, `0.824` `scalar_forget`), **`0.941 ± 0.003`** on unseen 2-token loops `motif2_L256` (vs. `0.183` `standard_rope`, `0.538` `unary_gated_qk`, `0.931` `scalar_forget`), and **`0.958 ± 0.002`** on `nonrep_L256` (vs. `0.210` `standard_rope`, `0.949` `scalar_forget`).
   - **Key–Value Overwrite & Long-Horizon Retention:** Cuts ID stale-overwrite errors by **`3.7×`** vs. `scalar_forget` (`3.2%` vs. `11.7%` on `id_rep`; `0.931` vs. `0.821` accuracy), beats `scalar_forget` on OOD `rep_L256` overwrite/untouched recall (**`0.816 / 0.842`** vs. `0.693 / 0.787`), and eliminates $2\pi$ multi-lap OOD `U=24` aliasing (**`0.865 ± 0.025`** acc, `8.4%` stale err, **`0.677`** untouched retention — matching or beating `scalar_forget` on every split).
2. **Super-additive `Semantic Clock × Value Rotation × 2-Channel Flash Spiral` interaction:**
   Fixed-step Value rotation (`standard_rope_qkv`) yields **no gain** (`0.157` on `rep_L256`; `0.095` on OOD `U=24` untouched retention). Combining the 1D causal EMA novelty clock, Value rotation, and 2 TensorCore-aligned non-rotary Q/K spiral channels unlocks both rotary bandpass precision and monotonic anti-aliasing **100% inside unmodified `is_causal=True` FlashAttention** (`attn_mask=None`), requiring zero custom attention kernels and cutting the $O(d_g^2)$ Gram outer-product scan completely.

---

## 3. Exact Compute Request & Scaling Plan

We request compute to run the **Chinchilla-optimal 350M and 1.3B pre-registered scaling comparison** (`FineWeb-Edu` + `The Stack v2 / Python`, `T_train = 4096`, evaluated out to `T_eval = 32,768` on RULER / Needle-in-a-Haystack, multi-hop code/state tracking, and standard zero-shot benchmarks):

| Stage | Backbone | Arms | Tokens / Arm | Compute (`8x H100` or `TPU v5e-64`) | Est. Cost (`~$2.50–$3.50/GPU-hr`) |
|---|---|---:|---:|---:|---:|
| **Stage 1: 350M Factorial** | 24L, `d=1024`, `H=16` | 4 (`standard_rope`, `unary_gated_qk`, `flash_scalar_forget`, `state_gated_v2`) | `8B` | ~110 H100 GPU-hrs | ~$330 |
| **Stage 2: 1.3B Flagship** | 24L, `d=2048`, `H=16` | 2 (`standard_rope` vs. Stage-1 winner, 2 seeds or 1x `28B` run) | `28B` | ~380 H100 GPU-hrs | ~$1,140 |
| **Total Requested** | | | | **~490 H100 GPU-hrs** | **~$1,500** |

---

## 4. Open-Science Deliverables

1. **Drop-in single-file PyTorch / Triton / JAX layer** wrapping unmodified FlashAttention-2/3 (`<5%` wall-clock overhead).
2. **All pretrained 350M & 1.3B checkpoints, training logs, and 24-layer clock-velocity diagnostics** published openly on HuggingFace & GitHub under MIT license, including full negative/failure-boundary reporting if any pre-registered gate fails.
