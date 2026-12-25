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

## 3. Short Abstract / Elevator Pitch (≤150 words — 146 words)
Rotary Position Embeddings (RoPE) advance phase by a blind token-index metronome ($\Phi_{m,j} = m\theta_j$) and leave Values unrotated—wasting rotary horizon on redundant spans, collapsing past $T_{\text{train}}$, and preventing subtractive cancellation of overwritten states. **Helical State-Gated RoPE** drives phase from a causal role-split EMA or split-depth clock ($O(T)$-memory TensorCore scan), extends relative rotation to Values ($R(+\Phi_m)\sum_n \alpha_{m,n} R(-\Phi_n)v_n$), and embeds 14-bit Dekker double-`bf16` helical damping inside **unmodified Hopper FlashAttention-3** with $O(1)$ immutable KV-cache state. Across 81 synthetic models and **`10.0B` `FineWeb-Edu` tokens (`20` parameter-matched `124M` H100 runs)**, it beats RoPE by **`-0.0332 ± 0.0048` nats ($t=-11.9, p=0.007$; `3.4449` NLL and `58.46` vs. `62.04` `WikiText-103` PPL via role-split clocking; `25.04` vs. `27.52` Python PPL)**, holds flat zero-shot perplexity to **`16k` (`16×` $T_{\text{train}}$)** beating `YaRN`, preserves **`64%–88%` role-split frozen-clock `16k` untouched recall** (`7%` FoX, `10%` RoPE), and runs at **`94%–98%` training and `97%–98%` `CUDAGraph` decode parity** on **`1.3B` GQA H100s**.

---

## 4. Preliminary Results & Technical Readiness (≤250 words — 244 words)
All PyTorch/Triton/JAX ops (`torch.compile`, `CUDAGraph`, and TPU Pallas `splash_attention` native), tests, pre-registrations, and `350M`/`1.3B` DDP + FSDP scaling runners are open-sourced under MIT:

1. **`124M` Pretraining & 11-Checkpoint Audit (`20` H100 runs × `500M` tok = `10.0B` tok, matched to `123.57M–123.59M`):**
   - Beats `standard_rope` across `3/3` seeds: **`3.4530 ± 0.0016` vs. `3.4861 ± 0.0034` nats** (`PPL 31.59` vs. `32.66`, $t=-11.9, p=0.007$), with role-split **`split_ema2_rolesplit_60_4`** reaching **`3.4449` (`1.31M`) / `3.4503` (full `5.0M` vs. `3.4868` RoPE)** at `453.6k tok/s`.
   - Transfers zero-shot to **`WikiText-103` (`PPL 58.46` vs. `62.04`)**, **`LAMBADA` (`PPL 137.3–138.0` vs. `164.5`)**, and **`1.84M`-token Python (`PPL 25.04` `split_ema2_unary10`, `27.48` `v21_rolesplit` vs. `27.52` RoPE)**, beating Q/K-only gating (`3.4847`), unclamped Dekker `FoX` (`3.4746`, `LAMBADA 161.3`), and constant-clock `fixed_spiral` (`3.4723`).
2. **Zero-Shot `16×` (`1,024 → 16,384`) Extrapolation & 100%-Frozen-Clock Recall:**
   - Unprobed NLL holds flat to **`16k` (`PPL 28.9–31.4` stream; `3.361–3.445` on `16k+` docs)** with zero rescaling, beating RoPE (`PPL 789`), static `YaRN` (`3.568 / 3.607`), and `Dynamic-YaRN` (`5.109 / 4.642`).
   - With 100% frozen clocks at `16k`, **`split_ema2_rolesplit_60_4` retains `82.8% / 64.1%` prose and `77.3% / 88.3%` boilerplate** (`unary_60_4`: `78.1% / 78.1%`), whereas `FoX` (`98.4% / 7.0%`) and `fixed_spiral` (`50.8% / 6.2%`) erase `>=93%` of untouched facts.
3. **Production `350M` / `1.3B` `16:4` GQA (`d_head=128`) PyTorch DDP & JAX/Pallas TRC Stack Verified:**
   - Fused `W_qkvu` (`99.71%` MLP kept, 16-aligned `d_ff`) + `124+4` Dekker `bf16` + role-split floor ($\epsilon_0 \equiv 0$ vault + `0.85` ruler) achieves **`0.94×–0.98×` H100 training**, **`0.97×–0.98×` `CUDAGraph` decode**, and **`0.0191`-nat `64k` precision (`481×` sharper)**.

---

## 5. Exact Compute Budget Requested

- **Prime Intellect Request (`490` H100 GPU-hours / `~$1,500` on `1×8 H100` node for ~2.5 days):**
  - *Stage 1 (`350M` GQA, 24L, `d=1024`, `H_q=8, H_kv=4` `2:1` GQA, `d_head=128`, `8B` non-overlapping tokens/arm on `85% FineWeb-Edu + 15% The Stack v2` code):* 4-arm post-audit GQA factorial (`standard_gqa_rope`, `fox_dekker_gqa`, `split_ema2_linear_gqa`, `helical_gqa_v21`, plus dedicated-cosine `6.2B` IsoFLOP baseline) at $T_{\text{train}} = 4096$ (`~110` H100-hrs).
  - *Stage 2 (`1.2B` / `1.3B`-class `16:4` GQA, 24L, `d=2048`, `H_q=16, H_kv=4`, `d_head=128`, `28B` non-overlapping tokens/arm):* Chinchilla-optimal flagship comparison (`standard_gqa_rope` vs. Stage-1 winning role-split `helical_gqa_v21` / `split_ema2_linear_gqa`, `~380` H100-hrs), evaluated 100% zero-shot out to $T = 65,536$ on RULER, RepoBench/HumanEval Python tracking, LAMBADA, WikiText-103, MMLU, and GSM8K.
- **Google TRC Request (30-day `v5e-64` or `v4-64` slice):**
  - Native JAX/Pallas port of the associative two-level chunked EMA scan + `124+4 = 128` Dekker double-`bf16` Pallas SplashAttention helix for `350M`, `1.3B`, and `2.8B` Chinchilla scaling laws (`FineWeb-Edu` + `The Stack v2`), releasing all checkpoints, logs, and JAX/PyTorch kernels under MIT license.
