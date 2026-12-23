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

## 3. Short Abstract / Elevator Pitch (≤150 words — 139 words)
Standard Rotary Position Embeddings (RoPE) advance phase by a blind token-index metronome ($\Phi_{m,j} = m\theta_j$) and leave Values unrotated—wasting rotary horizon on redundant spans, collapsing past $T_{\text{train}}$, and preventing subtractive cancellation of overwritten states. **Helical State-Gated RoPE** drives phase from a data-dependent causal EMA cosine-novelty clock ($O(T)$-memory TensorCore chunk scan), extends relative rotation to Values ($R(+\Phi_m)\sum_n \alpha_{m,n} R(-\Phi_n)v_n$), and embeds 14-bit Dekker double-`bf16` helical damping directly inside **unmodified Hopper FlashAttention-3** with $O(1)$ immutable KV-cache state. Across 81 synthetic models and **`7.5B` `FineWeb-Edu` tokens (`15` parameter-matched `124M` H100 runs)**, it beats RoPE by **`-0.0332 ± 0.0048` nats ($t=-11.9, p=0.007$, `~1.29×` token efficiency; `-0.055` nats on `WikiText-103`)**, holds flat zero-shot perplexity to **`16k` (`16×` $T_{\text{train}}$)** beating static/dynamic `YaRN`, lifts `4×` KV-overwrite from `13.7%` to **`85.3%–96.5%`** (`90%–96.1%` untouched), and runs at **`94%–98%` training and `97%–98%` `CUDAGraph` decode parity** on our **`1.3B` `16:4` GQA (`d_head=128`) H100 engine**.

---

## 4. Preliminary Results & Technical Readiness (≤250 words — 232 words)
All PyTorch/Triton custom ops (`torch.compile` and `CUDAGraph` native), tests, pre-registrations, and `124M` + `1.3B` GQA pipelines are open-sourced under MIT:

1. **`124M` Pretraining, 6-Checkpoint Audit & Zero-Shot Transfer (`15` H100 runs × `500M` tok = `7.5B` tok, matched to `123.59M` within `<0.00035%`):**
   - Beats `standard_rope` across `3/3` seeds: **`3.4530 ± 0.0016` vs. `3.4861 ± 0.0034` nats** (`PPL 31.59` vs. `32.66`, paired $t=-11.9, p=0.007$; full `5.0M` shard `3.4544–3.4577` vs. `3.4868`), winning in raw H100 wall-clock seconds.
   - Transfers zero-shot to **`WikiText-103` (`PPL 58.73` vs. `62.04`)**, **`LAMBADA` (`PPL 138.0` vs. `164.5`)**, and **`1.84M`-token Python code (`PPL 26.73` vs. `27.52`)**, outperforming Q/K-only gating (`3.4847`), authentic unclamped 14-bit Dekker `FoX` (`3.4746`, `LAMBADA 161.3`, `60.2%` `4k` untouched), and constant-clock `fixed_spiral` (`3.4723`, `8.2%` `4k` untouched).
2. **Zero-Shot `16×` (`T = 1,024 → 16,384`) Extrapolation & State Tracking:**
   - Unprobed cross-entropy holds flat to **`16k` (`PPL 29.0–29.7` stream; `3.370–3.397` nats on `16k+` single docs)** with zero rescaling, beating raw RoPE (`PPL 789`), static `YaRN` (`3.568`), and per-position `Dynamic-YaRN` (`5.109`), while reaching **`85.3%–96.5%` overwritten / `89.7%–96.1%` untouched** `4k` KV recall (`13.7% / 19.1%` RoPE) and spontaneous `~4×` 12-layer linguistic clock compression (`1.53×–1.73×` clause-boundary lift).
3. **Production `1.3B` `16:4` GQA (`d_head = 128`) `v2.1` Engine Verified on H100:**
   - Fused `W_qkvu` (`99.71%` SwiGLU MLP kept) + `124+4` Dekker `bf16` + syntactic floor $\epsilon_k$ + single-kernel Triton `T=1` decode achieves **`0.94×–0.98×` compiled training speed (`1k..16k`)**, **`0.97×–0.98×` `CUDAGraph` decode speed**, and **`0.0191`-nat `64k` precision (`481×` sharper than single-`bf16`)**.

---

## 5. Exact Compute Budget Requested

- **Prime Intellect Request (`490` H100 GPU-hours / `~$1,500` on `1×8 H100` node for ~2.5 days):**
  - *Stage 1 (`350M` GQA, 24L, `d=1024`, `d_head=128`, `8B` tokens/arm on `85% FineWeb-Edu + 15% The Stack v2` code):* 4-arm post-audit GQA factorial (`standard_gqa_rope`, `fox_dekker_gqa`, `unary_spiral_gqa_dekker`, `helical_gqa_v21`, plus `6.2B` IsoFLOP baseline) at $T_{\text{train}} = 4096$ (`~110` H100-hrs).
  - *Stage 2 (`1.3B` `16:4` GQA, 24L, `d=2048`, `H_q=16, H_kv=4`, `d_head=128`, `28B` tokens/arm):* Chinchilla-optimal flagship comparison (`standard_gqa_rope` vs. Stage-1 winning `helical_gqa_v21`, `~380` H100-hrs), evaluated 100% zero-shot out to $T = 65,536$ on RULER, RepoBench/HumanEval Python tracking, LAMBADA, WikiText-103, MMLU, and GSM8K.
- **Google TRC Request (30-day `v5e-64` or `v4-64` slice):**
  - Native JAX/Pallas port of the associative two-level chunked EMA scan + `124+4 = 128` Dekker double-`bf16` Pallas SplashAttention helix for `350M`, `1.3B`, and `2.8B` Chinchilla scaling laws (`FineWeb-Edu` + `The Stack v2`), releasing all checkpoints, logs, and JAX/PyTorch kernels under MIT license.
