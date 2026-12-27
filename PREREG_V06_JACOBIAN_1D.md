# Pre-Registration: `v0.6.0` 1D Riemannian Jacobian Measure & Bounded-Error Physical KV Eviction (`V06_JACOBIAN_1D`)

**Date:** 2026-12-26  
**Repository:** `/Users/peterwei/wokshop/state-gated-rope` (zero edits to any frozen `v0.5.0` confirmatory artifact)  
**Estimated Cloud Budget:** **`~$3.00–$3.50`** total across 2 parallel Modal H100 runs (`~20 min` wall-clock @ `~$4.29/hr`)

---

## 1. Scientific Hypothesis

In `v0.5.0`, Helical State-Gated RoPE freezes `98%` of ambient-noise pause ticks on `124.8M` `kyutai/mimi` speech (`1.009×` vault clock vs. `4.604×` FoX) and pauses across redundant text boilerplate—preventing rotary phase drift—yet still leaves all $K$ low-novelty keys live in the softmax denominator (`+ln(K)` dwell dilution) and in KV-cache VRAM.

Embedding the exact 1D Riemannian change-of-variables Jacobian measure $b_{n,k} = \beta_k \log(g_{n,k} + \varepsilon)$ ($\varepsilon = 10^{-4}$) strictly into the **key-side** of the existing 4 Dekker `124+4` channels (`0` extra parameters, `0` extra FLOPs, immutable KV cache, unmodified Hopper FlashAttention-3):
$$z^{(q)}_{m,k} = \frac{\sqrt{128}}{s_{\text{bf16}}}\,\lambda_k C_{m,k}, \qquad z^{(k)}_{n,k} = \frac{\sqrt{128}}{s_{\text{bf16}}}\Big(\lambda_k C_{n,k} + \beta_k \log(g_{n,k} + \varepsilon)\Big)$$
trained with linear warmup $\beta: 0 \to 1$ over the first `10%` of steps (preventing cold-start induction-head stalls) and role-split $\beta_{H_{\text{kv}}-1} \equiv 0$ on the local/syntactic ruler group, should:
1. Preserve ID text/code/speech modeling quality without regression, AND
2. Unlock **provably bounded-error physical KV-cache eviction** (dropping past memory keys with $g_{n,k} < \tau$) on real `124.8M` `22-min` (`16k`) speech streams and real `127M` `16k` prose/boilerplate streams with dramatically smaller NLL & logit shock than matched Naive ($\beta = 0$) baselines and equal-KV-budget Sink+Window truncation.

---

## 2. Pre-Registered Parallel H100 Runs (`500.17M` Tokens/Arm, `seed = 0`, `0` Extra Parameters)

1. **Audio Arm 9 — `split_ema2_jacobian_audio` (`124.83M` params, `12L, d=1024, 8:4 GQA, d_head=128`, `kyutai/mimi` RVQ-0):**
   - Exact architecture, initialization, data cursor, and `1,908`-step (`500.17M`-token) schedule of saved Arm 6 (`split_ema2_linear_audio_seed0.pt`), PLUS `enable_jacobian=True, jacobian_eps=1e-4, jacobian_ruler_zero=True` with linear `beta: 0.0 -> 1.0` warmup over steps `0..190` (`10%`).
   - Direct paired audit against saved Arm 6 (`β = 0`) and Arm 8 (`hk = 0` NoPE) on `MLS Val/Test`, `VoiceBank-DEMAND` (`5` regimes + vault clock ratios), `16k` single chapters, `T = 1k/4k/8k` matched-control speaker resumption, AND **physical KV eviction** (`tau ∈ {0.02, 0.05, 0.10}`, `W_recent = 32`, `W_ruler = 64`) on `T = 16,384` chapters & `VoiceBank noisy+2s`, plus equal-KV-budget Sink+Window on Arm 6 & `standard_rope`.
2. **Text+Code `127M` GQA — `split_ema2_jacobian_gqa` (`127.02M` params, `8L, d=1024, 8:4 GQA, d_head=128`, `85% FineWeb-Edu + 15% CodeSearchNet-Python`):**
   - Exact architecture, `cfg`, data mixture, and `500.17M`-token schedule of saved `split_ema2_linear_gqa_seed0.pt`, PLUS `enable_jacobian=True, jacobian_eps=1e-4, jacobian_ruler_zero=True` with linear `beta: 0.0 -> 1.0` warmup over the first `10%` of steps.
   - Direct paired audit against saved `split_ema2_linear_gqa_seed0.pt` (`β = 0`) and `standard_gqa_rope_seed0.pt` on combined `85/15` NLL, `5M` FineWeb, Python All + `>=8`/`>=12`-space indent, `WT-103`, `LAMBADA`, `n = 64` `16k` single docs, frozen-clock `16k` prose & boilerplate recall, AND **physical KV eviction** (`tau ∈ {0.02, 0.05, 0.10}`, `W_recent = 32`, `W_ruler = 64`) on `n = 64` `16k` docs & `16k` boilerplate vs. saved Naive `β = 0` and equal-KV Sink+Window.

---

## 3. Binary Pass / Bounded-Result Gates (`J1`–`J3`)

- **`J1` (ID & Code Parity):**
  - Speech: `split_ema2_jacobian_audio` MLS Test NLL `<= 3.752` (`<= +0.015` vs. Arm 6 `3.7371`, still beating FoX `3.7553` & RoPE `3.7737`).
  - Text+Code: `split_ema2_jacobian_gqa` combined `85/15` NLL `<= 3.388` (`<= +0.015` vs. `3.3729`, still beating RoPE `3.4087`) AND Python `>=12`-space indent `<= 3.20` (still beating RoPE `3.251`).
- **`J2` (Real-Scale Bounded-Error Physical KV Eviction — Speech):**
  - At `tau = 0.05` on `T = 16,384` single chapters and `VoiceBank noisy+2s` (with `>= 30%` memory-group KV evicted), `split_ema2_jacobian_audio` achieves `|ΔNLL_evict| <= 0.03` nats, `>= 3×` lower eviction logit shift / NLL shock than saved Naive `β = 0` Arm 6, AND beats equal-KV Sink+Window.
- **`J3` (Real-Scale Bounded-Error Physical KV Eviction — Text+Code):**
  - At `tau = 0.05` on `16k` boilerplate & `n = 64` `16k` single docs, `split_ema2_jacobian_gqa` achieves `>= 3×` lower eviction logit shift / NLL shock than saved Naive `β = 0` `split_ema2_linear_gqa` while preserving `16k` recall cleanly under physical eviction.

### Decision & Reporting Rule
- All numbers are saved verbatim to `results/v06_jacobian_1d.{json,md}` regardless of outcome.
- If `J1 + J2` (and/or `J3`) pass: promote 1D Jacobian KV eviction into Paper 1 `v0.6.0` main text (§2.4 / §5.7) + update `GRANT_SUBMISSION_READY.md` with opt-in Jacobian recommendation.
- If either fails or shows a modest trade-off: report candidly as a real-scale boundary result in Appendix E while keeping `v0.5.0`'s locked Stage-1 defaults intact.
