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
Standard Rotary Position Embeddings (RoPE) advance positional phase via a blind token-index metronome ($\Phi_{m,j} = m\theta_j$) and leave Value vectors unrotated—wasting rotary horizon on redundant spans, collapsing beyond $T_{\text{train}}$, and restricting softmax aggregation to strictly positive weights that cannot actively cancel overwritten states. **Helical State-Gated RoPE** replaces fixed index counting with a causal EMA cosine-novelty clock ($g_t = \tanh(\kappa(1 - \cos(u_t, S_{t-1})))$, compiled via a two-level TensorCore parallel chunk scan in $O(T)$ memory), extends relative phase rotation to Values ($R(+\Phi_m)\sum_n \alpha_{m,n} R(-\Phi_n)v_n$), and embeds 2 helical anti-aliasing coordinates directly inside **unmodified `d_head = 64` FlashAttention-3** at **`~90%` native H100 hardware speed** with $O(1)$ (`33`-float/head) immutable KV-cache state. Across 81 synthetic models and **`4.5B` `FineWeb-Edu` tokens across nine parameter-matched `124M` H100 runs (`3/3` seeds)**, it beats standard RoPE by **`-0.0332 ± 0.0048` nats (`~1.29×` token efficiency, faster in raw GPU seconds)** and lifts zero-shot $4\times$ ($T=4096$) KV-overwrite from `13.7%` to **`85.3%`** (`89.7%` untouched retention).

---

## 4. Preliminary Results & Technical Readiness (250 words)
All code, fused `@triton.jit` custom PyTorch ops (`torch.compile`-compatible with zero graph breaks), unit tests, pre-registrations, and `124M` training pipelines are already implemented, verified on H100s, and open-sourced:

1. **Outright `124M` `FineWeb-Edu` Pretraining Perplexity & Wall-Clock Win (`9` H100 runs × `500M` tokens = `4.5B` tokens, strictly parameter-matched to `123.59M` within `<0.00035%` by reducing gated MLP width $d_{\text{ff}}$ from `3072` to `2880`):**
   - `v2_spiral_62_2` (`3` seeds): **`3.4530 ± 0.0016` nats (`PPL 31.59 ± 0.05`)** (`v2_spiral_qkv`: `3.4494` / `PPL 31.48`)
   - `standard_rope` (`3` seeds): **`3.4861 ± 0.0034` nats (`PPL 32.66 ± 0.11`)** (**paired `Δ = -0.0332 ± 0.0048` nats**, `>10σ`)
   - Stateless `unary_gated_qk` (`3.4847`) and *FoX*-style `flash_scalar_forget` (`3.5000`, driven by the exact same EMA gate without rotary phase) both fail to improve perplexity.
   - Fused single-pass Triton rotary kernels + `bf16` TensorCore chunked EMA scan achieve **`440.7k tok/s` (`0.89×`) at $T=1024$** and **`359.1k–359.9k tok/s` (`0.90×`) at $T=4096$**, beating `standard_rope` in raw H100 wall-clock seconds (`3.5710` @ `650s` vs. `3.5988` @ `659s`).
2. **Zero-Shot $4\times$ ($T_{\text{train}}=1024 \to T_{\text{eval}}=4096$) Real-Prose Extrapolation (`11` H100 runs = `5.5B` tokens total):**
   - **Unprobed Natural-Prose Perplexity (`Figure 4`, zero fine-tuning, zero NTK/YaRN scaling):** Cross-entropy *continues decreasing* past $T_{\text{train}} = 1024$ (`3.4656 → 3.4334` nats / **`PPL 31.0`** at $t = 3\text{k}..4\text{k}$ vs. **`PPL 390.0`** for `standard_rope`, `12.6×` lower perplexity) and stays flat at **`PPL 31.8 → 32.0` vs. `280.2`** across `128` contiguous single-document `4k+` articles (zero `EOT` resets).
   - **KV-Overwrite & Retention at $T = 4096$:** Reaches **`85.3% ± 2.3%` overwritten / `89.7% ± 6.1%` untouched** in `FineWeb-Edu` prose (`86.7% / 94.4%` boilerplate; `95.3%` untouched in `v2_spiral_qkv`), vs. `13.7% / 19.1%` for `standard_rope` and `55.9% / 22.7%` for `FoX` decay.
3. **Emergent 12-Layer Linguistic Clock Hierarchy:**
   - Across `36/36` layers, unsupervised clocks compress `~4×` across depth (`L0: 0.58` → `L7–L10: 0.13–0.15`) and fire **`1.53×–1.73×` harder** at clause/punctuation boundaries.

---

## 5. Exact Compute Budget Requested

- **Prime Intellect Request (`490` H100 GPU-hours / `~$1,500` on `1×8 H100` node for ~2.5 days):**
  - *Stage 1 (`350M`, 24L, `d=1024`, `H=16`, `8B` tokens/arm):* 4-arm factorial (`standard_rope`, `unary_gated_qk`, `flash_scalar_forget`, `v2_spiral_62_2`) at $T_{\text{train}} = 4096$ (`~110` H100-hrs).
  - *Stage 2 (`1.3B`, 24L, `d=2048`, `H=16`, `d_head=128`, `28B` tokens/arm):* Chinchilla-optimal flagship comparison (`standard_rope` vs. `v2_spiral`, `~380` H100-hrs), evaluated zero-shot out to $T = 32,768$ on RULER, multi-hop code/state tracking, MMLU, GSM8K, and HumanEval.
- **Google TRC Request (30-day `v5e-64` or `v4-64` slice):**
  - Native JAX/Pallas port of the associative two-level chunked EMA scan + `126+2 = 128` Pallas SplashAttention helix for `350M`, `1.3B`, and `2.8B` Chinchilla scaling laws (`FineWeb-Edu` + `The Stack v2`), releasing all checkpoints, logs, and JAX/PyTorch kernels under MIT license.
