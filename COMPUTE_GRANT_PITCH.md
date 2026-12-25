# Compute Grant Proposal: Helical State-Gated RoPE (350M & 1.2B Chinchilla Scaling)

*Prepared for **Prime Intellect Fast Compute Grants** and **Google TPU Research Cloud (TRC)**. All code, pre-registrations, and benchmark logs are open-science / MIT-ready.*

---

## 1. One-Paragraph Summary

Standard Rotary Position Embeddings (RoPE) advance positional phase by a blind token-index metronome ($\Phi_{m,j} = m \cdot \theta_j$) and leave Value vectors unrotated—wasting rotary horizon on redundant/boilerplate spans, collapsing beyond $T_{\text{train}}$, and restricting softmax aggregation to strictly positive weights that cannot actively cancel overwritten states. **Helical State-Gated RoPE (`helical_gqa_v21` & `split_ema2_linear_gqa`)** drives phase from a causal data-dependent prefix clock (role-split EMA cosine novelty compiled via a two-level TensorCore chunked scan in $O(T)$ memory, or shallow `L0–L1` EMA paired with deep `1`-float/group linear clocks), extends relative phase rotation to Values ($R(+\Phi_m)\sum_n \alpha_{m,n} R(-\Phi_n)v_n$), and embeds 14-bit Dekker double-`bf16` helical anti-aliasing coordinates (`60+4` at `d_head = 64`; `124+4` at `d_head = 128`) directly inside **100% unmodified Hopper cuDNN FlashAttention-3 (`is_causal=True, enable_gqa=True`)** at **`94%–98%` native H100 training and `97%–98%` `CUDAGraph` decode speed** with $O(1)$ write-once immutable KV-cache prefix state (`352`–`3,168` floats across a 24-layer `1.2B` GQA model).

---

## 2. Empirical Evidence Already Established (`10.0B` `FineWeb-Edu` Tokens Across 20 H100 Runs at 124M + 81 Synthetic Models)

### A. 12-Layer / 124M Real-BPE `FineWeb-Edu` Scale (`20` H100 Runs × `500M` Tokens = `10.0B` Tokens, Strictly Parameter-Matched to `123.57M–123.59M`)
Even while reducing MLP hidden units (`d_ff`) to hold total parameter count strictly matched to `standard_rope`, **`v2_spiral_62_2` (`d_head = 64` native cuDNN FA3)** and our 14-bit Dekker `60+4` variants cleared every pre-registered benchmark across **`3/3` random seeds (`0, 1, 2`)** plus an **11-checkpoint unprobed & 100%-frozen-clock `16k` (`16×`) closure & role-split synthesis audit** (`results/decisive_closure_124m.md`, `results/rolesplit_closure_124m.md`):

1. **Outright Pretraining Perplexity, Code & Discourse Transfer, & Wall-Clock Win (`t = -11.9, p = 0.007` across 3 seeds):**
   - Held-out `FineWeb-Edu` validation loss: **`3.4530 ± 0.0016` nats (`PPL 31.59 ± 0.05`)** for `v2_spiral_62_2` across 3 seeds—and **`3.4449` (`1.31M`, `PPL 31.34`) / `3.4503` (full `5.0M` shard, `PPL 31.51`)** for our role-split **`split_ema2_rolesplit_60_4`** synthesis (`3.4503–3.4577` across all eight data-dependent helical variants)—vs. **`3.4861 ± 0.0034` nats (`PPL 32.66 ± 0.11`, full `5.0M`: `3.4868`)** for `standard_rope` (**paired `Δ = -0.0332 ± 0.0048` nats**, `t = -11.9, p = 0.007`, widening to **`-0.0365` nats on full `5M` / `-0.0412` on `1.31M`** under role-split clocking; `~1.29×+` token efficiency), beating Q/K-only `unary_gated_qk` (`3.4847`), authentic unclamped 14-bit Dekker *FoX* (`fox_dekker_scalar`, `3.4746` full `5M`), and constant-clock `fixed_spiral_62_2` ($g_t \equiv 1$, `3.4723` full `5M`).
   - **Zero-Shot Discourse & Python Code Transfer (pure unprobed checkpoints):** Role-split **`split_ema2_rolesplit_60_4`** (`L0–L1` role-split EMA + `L2–L11` multi-timescale `[-4.5..+2.0]` 1-float linear clocks, `5.2×` smaller recurrent KV state, `453.6k tok/s`) leads **`WikiText-103` test (`PPL 58.46` vs. `62.04`, `-0.0594` nats)** and matches full-12-layer EMA on **`LAMBADA` (`PPL 138.0` / `18.32%` acc vs. `164.5` RoPE, `-18.2` PPL better than uniform zero-bias `split_ema2_unary10` `156.2`)**, while uniform-bias `split_ema2_unary10_dekker_60_4` leads overall `1.84M`-token Python code (`PPL 25.04` vs. `27.52`), `v2_spiral_dekker_60_4` leads deep `>=12`-space first-token indentation (`8.364` vs. `8.695`), and role-split EMA **`v21_rolesplit_dekker_60_4`** improves full-EMA Python code by `-2.07` PPL (`27.48` vs. `29.55`).
   - **Faster in raw H100 GPU dollars/seconds & Production `350M`/`1.2B` (`1.17B` tied) PyTorch DDP + JAX/Pallas TRC Stack Verified:** Fused `124M` Triton kernels achieve **`433.7k–455.2k tok/s` (`0.87×–0.92×`) at `T=1024`** and **`352.8k–376.6k tok/s` (`0.88×–0.94×`) at `T=4096`**, and our **production `1.2B` (`1.17B` tied / `1.3B`-class) `16:4` GQA (`d_head = 128`) `v2.1` engine** (`state_gated_rope/gqa_v21.py`, TensorCore 16-aligned `d_ff`, `99.71%` MLP kept, role-split $\epsilon_0 \equiv 0$ retrieval wire + uncapped syntactic ruler + `split_ema2_linear_gqa`, paired with multi-GPU `train_gqa_scale.py` and multi-host 24-layer JAX/TPU Pallas SplashAttention `train_jax_tpu_scale.py`) is **verified on H100 80GB at `0.939× / 0.951× / 0.980×` compiled training throughput (`T = 1k / 4k / 16k`), `0.968× / 0.981×` `CUDAGraph` `T = 1` decode parity (`B = 1 / 32`), and `0.0191`-nat helical precision at `T = 65,536` (`64k` tokens, `481×` sharper than single-`bf16`)**.
2. **Zero-Shot `4×` (`4,096`), `8×` (`8,192`), and `16×` (`16,384`) Extrapolation & 100%-Frozen-Clock Recall (`T_train = 1024`):**
   - **Pure Unprobed Natural-Prose Perplexity (`4k → 8k → 16k`, zero rescaling):** Cross-entropy holds flat out to **`T = 16,384` (`16×` trained length: `3.365–3.503` nats stream; `3.361–3.500` nats across `16k+` single documents)**, beating `standard_rope` (`PPL 789`), streaming `Dynamic-YaRN` (`5.109` / `4.642`), and oracle `Static-YaRN` (`3.568` / `3.607`).
   - **100%-Frozen-Clock Multi-Key KV-Overwrite Out to `T = 16,384` (`16×` OOD):** With 100% of clock/helical weights frozen during format probing, role-split **`split_ema2_rolesplit_60_4` lifts `16k` untouched prose recall `+33.6 pp` (`82.8% / 64.1%` vs. `81.2% / 30.5%` all-head-floor `split_ema2_unary10`) and reaches `#1` streaming `16k` boilerplate untouched recall (`77.3% / 88.3%`, `+48.5 pp`)**, alongside `unary_spiral_dekker_60_4` (`78.1% / 78.1%` prose) and `v2_spiral_dekker_60_4` (`84.4% / 54.7%` prose), whereas authentic `fox_dekker_scalar` (`98.4% / 7.0%`), `fixed_spiral_62_2` (`50.8% / 6.2%`), and `standard_rope` (`8.6% / 10.2%`) erase `>=90%` of early facts.
3. **Unsupervised 12-Layer Linguistic Clock Hierarchy (`36/36` Healthy Layers Across 3 Seeds):**
   - Without boundary supervision, clock tick rates spontaneously compressed **`~4×` across depth** (`L0: mean(g) ≈ 0.58` subwords → `L4: 0.34` clauses → `L7–L10: 0.13–0.15` discourse events) while firing **`1.52×–1.73×` harder** on tokens immediately following punctuation/newlines (`. , ; : \n`).

### B. 81-Model `2×2` Factorial Synthetic Dissection (`9 Arms × 3 Benchmarks × 3 Seeds`, `~82.9k` Matched Params)
- **Bandpass Semantic-Offset Recall (`1..12` random dwell, `k ∈ {4, 6, 8}` events back):** **`0.992 ± 0.003`** vs. **`0.019 ± 0.004`** (`standard_rope`), **`0.020 ± 0.005`** (`unary_gated_qk`), and **`0.072 ± 0.010`** (`scalar_forget`).
- **OOD `6.1×` Variable-Filler MQAR (`rep_L384` / `motif2_L256` / `nonrep_L256`):** **`0.915` / `0.941` / `0.958`** vs. `0.061 / 0.183 / 0.210` (`standard_rope`) and `0.824 / 0.931 / 0.949` (`scalar_forget`).
- **Synergy Proof:** Fixed-clock Value rotation (`standard_rope_qkv`) gave zero OOD gain (`0.157`), proving that Value phase transport specifically unlocks when driven by the stateful novelty clock.

---

## 3. Exact Compute Request & Pre-Registered Scaling Plan

We request compute to test whether the `~1.29×` pretraining compute multiplier and `4×–16×` zero-shot state-tracking elasticity hold (or widen, as gate parameter overhead drops from `6.25%` to `0.29%` of MLP width at `d_head = 128`) at **Chinchilla-optimal `350M` (`334.68M` tied) and `1.2B` (`1,166.38M` tied / `1.3B`-class) scale** (`85% FineWeb-Edu + 15% StarCoder Python`, `T_train = 4096 -> T_eval = 65,536` on RULER, multi-hop code/state tracking, LAMBADA, WikiText-103, HellaSwag, ARC-Easy/Challenge, and PIQA):

| Stage | Backbone | Arms | Tokens / Arm | Compute (`8× H100` or `TPU v5e-64`) | Est. Cost (`~$2.50–$3.50/GPU-hr`) |
|---|---|---:|---:|---:|---:|
| **Stage 1: 350M GQA Factorial** | 24L, `d=1024`, `H_q=8, H_kv=4` (`2:1` GQA), `d_head=128` (`334.68M` tied) | 4 (`standard_gqa_rope`, `fox_dekker_gqa`, `split_ema2_linear_gqa`, `helical_gqa_v21` + dedicated-cosine `6.2B` IsoFLOP baseline) | `8B` (`85%` FineWeb + `15%` StarCoder Python, sequential non-overlapping shards) | ~110 H100 GPU-hrs | ~$330 |
| **Stage 2: 1.2B (`1.17B` Tied / `1.3B`-Class) GQA Flagship** | 24L, `d=2048`, `H_q=16, H_kv=4` (`4:1` GQA), `d_head=128` | 2 (`standard_gqa_rope` vs. Stage-1 winning role-split `helical_gqa_v21` / `split_ema2_linear_gqa`; 3-seed replication on TRC `v5e-64`) | `28B` (sequential non-overlapping shards) | ~380 H100 GPU-hrs | ~$1,140 |
| **Total Requested** | | | | **~490 H100 GPU-hrs** | **~$1,500** |

---

## 4. Open-Science Deliverables

1. **Drop-in single-file PyTorch / Triton / JAX layer** running inside native `d_head ∈ {64, 128}` FlashAttention-3 & TPU Pallas SplashAttention (`94%–98%` training & `97%–98%` decode throughput, vLLM immutable prefix-cache compatible).
2. **All pretrained 350M & 1.2B checkpoints, training logs, and 24-layer clock-hierarchy diagnostics** released openly under MIT license, with full negative/boundary reporting on any pre-registered gate that fails.
