# Copy-Paste Compute Grant Application Packet (`metanoetes/state-gated-rope`)

Ready-to-paste fields for **Prime Intellect Fast Compute Grants** and **Google TPU Research Cloud (TRC)**.

---

## 1. Project Title
**Helical State-Gated RoPE: Event-Driven Phase Transport Inside Unmodified FlashAttention-3 (350M & 1.3B Chinchilla Scaling)**

## 2. Repository & Preprint Links
- **GitHub Repository (MIT License):** `https://github.com/metanoetes/state-gated-rope`
- **Compiled Preprint PDF (v0.2.0 Release):** `https://github.com/metanoetes/state-gated-rope/releases/download/v0.2.0/state_gated_rope.pdf`
- **Full Manuscript & Figures:** `https://github.com/metanoetes/state-gated-rope/blob/main/PAPER.md` (`paper/main.tex`)
- **Author Site:** `https://peterwei.org/state-gated-rope`

---

## 3. Short Abstract / Elevator Pitch (150 words)
Standard Rotary Position Embeddings (RoPE) advance positional phase via a blind token-index metronome ($\Phi_{m,j} = m\theta_j$) and leave Value vectors unrotated—wasting rotary horizon on redundant spans, collapsing beyond $T_{\text{train}}$, and restricting softmax aggregation to strictly positive weights that cannot actively cancel overwritten states. **Helical State-Gated RoPE** replaces fixed index counting with a causal EMA cosine-novelty clock ($g_t = \tanh(\kappa(1 - \cos(u_t, S_{t-1})))$, compiled via a two-level TensorCore parallel chunk scan in $O(T)$ memory), extends relative phase rotation to Values ($R(+\Phi_m)\sum_n \alpha_{m,n} R(-\Phi_n)v_n$), and embeds 2 helical anti-aliasing coordinates directly inside **unmodified `d_head = 64` FlashAttention-3** at **`~90%` native H100 hardware speed** with $O(1)$ (`33`-float/head) immutable KV-cache state. Across 81 synthetic models and **`6.0B` `FineWeb-Edu` tokens across twelve parameter-matched `124M` H100 runs (`3/3` seeds)**, it beats standard RoPE by **`-0.0332 ± 0.0048` nats (`~1.29×` token efficiency, faster in raw GPU seconds; `-0.0548` nats zero-shot on `WikiText-103`)**, holds flat zero-shot perplexity out to **`T = 16,384` (`16×` $T_{\text{train}}$)** beating `Dynamic-NTK` and `YaRN`, and lifts $4\times$ ($T=4096$) KV-overwrite from `13.7%` to **`85.3%`** (`89.7%` untouched retention).

---

## 4. Preliminary Results & Technical Readiness (250 words)
All code, fused `@triton.jit` custom PyTorch ops (`torch.compile`-compatible with zero graph breaks), unit tests, pre-registrations, and `124M` training pipelines are already implemented, verified on H100s, and open-sourced:

1. **Outright `124M` Pretraining Perplexity, Downstream NLP, & Wall-Clock Win (`12` H100 runs × `500M` tokens = `6.0B` tokens, strictly parameter-matched to `123.59M` within `<0.00035%` by reducing gated MLP width $d_{\text{ff}}$ from `3072` to `2880`):**
   - `v2_spiral_62_2` (`3` seeds): **`3.4530 ± 0.0016` nats (`PPL 31.59 ± 0.05`)** (`v2_spiral_qkv`: `3.4494` / `PPL 31.48`)
   - `standard_rope` (`3` seeds): **`3.4861 ± 0.0034` nats (`PPL 32.66 ± 0.11`)** (**paired `Δ = -0.0332 ± 0.0048` nats**, `>10σ`)
   - **Zero-Shot Downstream Transfer (`WikiText-103` & `LAMBADA`, pure unprobed checkpoints):** Beats `standard_rope` by **`-0.0548` nats on `WikiText-103` test (`PPL 58.73` vs. `62.04`)** and **`-16.1%` target PPL on `LAMBADA` (`137.98` vs. `164.55`, `18.34%` vs. `17.89%` acc)**.
   - **Full `124M` Component Controls:** Stateless `unary_gated_qk` (`3.4847`), *FoX*-style `flash_scalar_forget` (`3.5000`), and constant-clock `fixed_spiral_62_2` ($g_t \equiv 1$, `3.4674` at full $d_{\text{ff}}=3072$, zero `LAMBADA` gain, and **`8.2%` untouched early-fact collapse** at $T=4096$) confirm the stateful EMA semantic clock is essential.
   - Fused single-pass Triton rotary kernels + `bf16` TensorCore chunked EMA scan achieve **`440.7k tok/s` (`0.89×`) at $T=1024$**, **`359.1k–359.9k tok/s` (`0.90×`) at $T=4096$**, and **`17.7k tok/s` CUDA-Graphed $B=32$ $T=1$ KV-cached decode** (`fixed_spiral_62_2`: `24.6k` vs. `24.0k tok/s` `1.02×`), beating `standard_rope` in raw H100 wall-clock seconds (`3.5710` @ `650s` vs. `3.5988` @ `659s`).
2. **Zero-Shot $4\times$, $8\times$, & $16\times$ ($T_{\text{train}}=1024 \to T_{\text{eval}}=16,384$) Extrapolation vs. `Dynamic-NTK` & `YaRN`:**
   - **Unprobed Natural-Prose Perplexity (`4k` → `8k` → `16k`, zero fine-tuning, zero rescaling):** Cross-entropy holds flat all the way to **$T = 16,384$ (`16×` trained length: `3.3910` nats / `PPL 29.7` at $12\text{k}..16\text{k}$ stream; `3.397` nats on contiguous `16k+` single documents)**, beating `standard_rope` (`PPL 789`), `Dynamic-NTK` (`PPL 359`), and **`standard_rope + YaRN` (`3.568` stream / `3.607` single-doc, `-0.18` to `-0.21` nats advantage)** across every quarter at `4k`, `8k`, and `16k`.
   - **KV-Overwrite & Retention at $T = 4096$:** Reaches **`85.3% ± 2.3%` overwritten / `89.7% ± 6.1%` untouched** in `FineWeb-Edu` prose (`96.1%` `s0`; `86.7% / 94.4%` boilerplate), vs. `13.7% / 19.1%` for `standard_rope`, `55.9% / 22.7%` for `FoX` decay, and `90.6% / 8.2%` for constant-clock `fixed_spiral_62_2`.
3. **Emergent 12-Layer Linguistic Clock Hierarchy:**
   - Across `36/36` layers, unsupervised clocks compress `~4×` across depth (`L0: 0.58` → `L7–L10: 0.13–0.15`) and fire **`1.53×–1.73×` harder** at clause/punctuation boundaries.

---

## 5. Exact Compute Budget Requested

- **Prime Intellect Request (`490` H100 GPU-hours / `~$1,500` on `1×8 H100` node for ~2.5 days):**
  - *Stage 1 (`350M`, 24L, `d=1024`, `H=16`, `8B` tokens/arm):* 4-arm factorial (`standard_rope`, `unary_gated_qk`, `flash_scalar_forget`, `v2_spiral_62_2`) at $T_{\text{train}} = 4096$ (`~110` H100-hrs).
  - *Stage 2 (`1.3B`, 24L, `d=2048`, `H=16`, `d_head=128`, `28B` tokens/arm):* Chinchilla-optimal flagship comparison (`standard_rope` vs. `v2_spiral`, `~380` H100-hrs), evaluated zero-shot out to $T = 32,768$ on RULER, multi-hop code/state tracking, MMLU, GSM8K, and HumanEval.
- **Google TRC Request (30-day `v5e-64` or `v4-64` slice):**
  - Native JAX/Pallas port of the associative two-level chunked EMA scan + `126+2 = 128` Pallas SplashAttention helix for `350M`, `1.3B`, and `2.8B` Chinchilla scaling laws (`FineWeb-Edu` + `The Stack v2`), releasing all checkpoints, logs, and JAX/PyTorch kernels under MIT license.
