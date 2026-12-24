# Scaling Pre-Registration: Helical State-Gated RoPE at 350M & 1.2B GQA Chinchilla Scale

- **Date:** `2026-12-23`
- **Repository:** `https://github.com/metanoetes/state-gated-rope`
- **Runner & Architecture:** [`train_gqa_scale.py`](train_gqa_scale.py) · [`state_gated_rope/gqa_v21.py`](state_gated_rope/gqa_v21.py) · [`state_gated_rope/jax_gqa_v21.py`](state_gated_rope/jax_gqa_v21.py)
- **Target Compute Envelope:** `~490` H100 GPU-hours (`1×8` NVIDIA H100 80GB node via Prime Intellect) or 30-day `TPU v5e-64` / `v4-64` slice (via Google TPU Research Cloud).

> **Provenance Note:** All `124M` confirmatory files (`PREREG.md`, `PREREG_v2.md`, `PREREG_124M_BPE.md`, `results/decisive_closure_124m.*`) remain permanently frozen. This document locks in the Stage-1 (`350M`) and Stage-2 (`1.2B`) Grouped-Query Attention (`d_head = 128`) experimental protocol, TensorCore-aligned parameter matching, and promotion/kill gates *prior* to multi-GPU training.

---

## 1. Scientific Questions Beyond `124M`

1. **Q1 — Chinchilla-Optimal Compute Multiplier (`350M @ 8B` vs. `6.2B` Dedicated-Cosine IsoFLOP Baseline):**
   At `124M` (`500M` tokens, `d_head = 64`), gate parameters required reducing MLP width by `4.7%–6.25%` (`d_ff: 3072 -> 2880/2928`), yet Helical State-Gated RoPE improved validation loss by `-0.0332` nats (`~1.29×` token efficiency). Under `d_head = 128` GQA KV-group clock sharing (`H_q : H_kv`), gate parameter overhead drops to `< 1.0%` at `350M` (`2:1` GQA) and **`0.29%` at `1.2B` (`4:1` GQA)**—and *negative* (`split_ema2_linear_gqa` saves attention parameters relative to `standard_gqa_rope`). Does `helical_gqa_v21` or `split_ema2_linear_gqa` trained for `6.2B` tokens match or beat `standard_gqa_rope` trained on its own dedicated `8.0B`-token cosine schedule?
2. **Q2 — Role-Split GQA Pareto Synthesis (`eps_0 == 0` Vault + Uncapped `0.85` Syntactic Ruler + Split-Depth Linear Clocks):**
   With `n_kv_heads = 4` (`hk = 0` hard-masked to $\epsilon_0 \equiv 0, \lambda_0 = 5\times 10^{-4}$; `hk = 1, 2` multi-timescale discourse clocks; `hk = 3` uncapped syntactic ruler initialized at $\epsilon_3 = 0.85$), does a single GQA model simultaneously capture OOD prose discourse (`LAMBADA`, `WikiText-103`), deep Python indentation & code perplexity (`15%` code mix), and undecayed `4k -> 64k` (`16×` $T_{\text{train}}$) untouched early-fact recall?
3. **Q3 — Long-Horizon Zero-Shot Extrapolation (`T_train = 4,096 -> T_eval = 16k, 32k, 64k`) on `RULER` & Multi-Hop Variable Tracking:**
   Trained strictly at $T_{\text{train}} = 4,096$ without long-context continual fine-tuning or frequency rescaling, do data-dependent 14-bit Dekker `124+4` helical clocks generalize zero-shot out to `65,536` tokens on single/multi-key Needle-in-a-Haystack (`NIAH`), multi-hop variable reassignment chains (`RULER` Variable Tracking), and contiguous single-document perplexity?

---

## 2. Strictly Parameter-Matched & 32-Byte TensorCore-Aligned GQA Backbones

Every arm uses the exact same pre-norm Llama-3-style SwiGLU GQA Transformer ([`GQAScaleTransformer`](state_gated_rope/gqa_v21.py)) with `d_head = 128`, `rope_base = 500,000.0`, weight-tied embeddings (`V = 50,304`), `bf16` mixed precision, and **per-layer 16-multiple SwiGLU widths (`d_ff_l % 16 == 0` on every block via `compute_gqa_matched_layer_dffs`)** so every `Linear` GEMM hits 32-byte Hopper `wgmma` / TPU MXU fast paths with **`< 0.008%` parameter spread**:

### Stage 1: `334.7M` (`350M`-Class) `2:1` GQA Factorial (`24L, d_model=1024, H_q=8, H_kv=4, d_head=128`)

| Stage-1 Arm | Attention Clock & Geometry (`d_head = 128`) | Layer `d_ff` (`% 16 == 0`) | Total Tied Params | Spread vs. Baseline |
|---|---|---|---:|---:|
| `standard_gqa_rope` (`8.0B` & `6.2B` IsoFLOP) | Fixed index RoPE ($\Phi_m = m\theta$), unrotated `V` | `24 × 2816` | `334,676,992` | `0.0000%` |
| `fox_dekker_gqa` (`8.0B`) | Authentic unclamped `FoX` ($\log f_{t,k} = -\text{softplus}(-z)$), `124+4` Dekker decay, no RoPE | `22 × 2832 + 2 × 2816` | `334,677,088` | `0.00003%` |
| `split_ema2_linear_gqa` (`8.0B`) | `L0–L1` role-split EMA + `L2–L23` `1`-float multi-bias linear clocks (`352`-float 24L KV state) + `V`-rot + `124+4` Dekker | `17 × 2832 + 7 × 2816` | `334,685,390` | `0.00251%` |
| `helical_gqa_v21` (`8.0B`) | All-layer role-split EMA ($\epsilon_0 \equiv 0$ vault + discourse + `0.85` ruler) + `V`-rot + `124+4` Dekker | `8 × 2800 + 16 × 2784` | `334,677,352` | `0.00011%` |

### Stage 2: `1.17B` (`1.3B`-Class) `4:1` GQA Flagship (`24L, d_model=2048, H_q=16, H_kv=4, d_head=128`)

| Stage-2 Arm (`28.0B` Non-Overlapping Tokens/Arm) | Layer `d_ff` (`% 16 == 0`) | Total Tied Params | Spread vs. Baseline |
|---|---|---:|---:|
| `standard_gqa_rope` | `24 × 5504` | `1,166,379,008` | `0.0000%` |
| Stage-1 Pareto Winner: `helical_gqa_v21` | `24 × 5488` (`99.71%` MLP kept) | `1,166,379,368` | `0.00003%` |
| *(or)* Stage-1 Pareto Winner: `split_ema2_linear_gqa` | `9 × 5536 + 15 × 5520` | `1,166,395,598` | `0.00142%` |

---

## 3. Data Mixture, Optimization & Non-Overlapping Token Streaming

- **Corpus (`85%` Natural/Technical Prose + `15%` Source Code):**
  - `85%` `HuggingFaceFW/fineweb-edu` + `15%` permissively licensed Python / code (`The Stack v2` / structured Python), packed deterministically into sequential binary shards (`uint16`) with `<|endoftext|>` document delimiters and strictly disjoint `10M`-token prose and `5M`-token code validation shards.
  - **Zero token repetition:** Every arm consumes sequential non-overlapping global batches (`step * B_global * T_train`) across `8.0B` tokens (Stage 1) and `28.0B` tokens (Stage 2).
- **Hyperparameters:**
  - Context length $T_{\text{train}} = 4,096$.
  - **Stage 1 (`350M`, `8.0B` tok/arm):** Global batch `524,288` tok/step (`128 × 4,096`), `15,259` steps (`11,825` steps = `6.20B` tokens on its own dedicated cosine schedule for the IsoFLOP control), peak `lr = 4.0e-4 -> 4.0e-5`, `400`-step linear warmup, AdamW (`betas=(0.9, 0.95)`, `wd=0.1` on 2D tensors, `0.0` on norms/gates/1D, `grad_clip=1.0`).
  - **Stage 2 (`1.2B`, `28.0B` tok/arm):** Global batch `1,048,576` tok/step (`256 × 4,096`), `26,703` steps, peak `lr = 3.0e-4 -> 3.0e-5`, `500`-step warmup.

---

## 4. Pre-Registered Pass / Kill Gates & Deterministic Stage-1 → Stage-2 Selection Rule

1. **Gate S1 — Pretraining & Code Perplexity + IsoFLOP Multiplier:**
   Winning helical GQA arm beats `standard_gqa_rope` (`8.0B`) on combined held-out validation NLL (`85%` FineWeb-Edu + `15%` Python code) by **`>= 0.015` nats** AND matches or beats `standard_gqa_rope` (`8.0B`) at the `6.2B` IsoFLOP checkpoint (or beats the dedicated-cosine `6.2B` `standard_gqa_rope` run by `>= 0.015` nats).
2. **Gate S2 — Zero-Shot Long-Context `RULER` Extrapolation (`4k -> 16k -> 32k -> 64k`, 100% Frozen Clocks):**
   At $T = 16,384$ (`4×` $T_{\text{train}}$) and $T = 32,768$ (`8×` $T_{\text{train}}$), winning helical GQA arm beats `standard_gqa_rope` by **`>= +15 pp`** on multi-key variable-tracking overwrite accuracy AND beats `fox_dekker_gqa` by **`>= +25 pp`** on untouched early-fact retention.
3. **Gate S3 — Role-Split 24-Layer Clock Health:**
   Across `>= 20/24` layers, vault group `hk = 0` ($\epsilon_0 \equiv 0$) maintains low average tick rate ($\bar{g}_{l,0} \le 0.20$) while syntactic ruler group `hk = 3` maintains active counting ($\bar{g}_{l,3} \ge 0.50$), with non-degenerate discourse variance ($\text{std}(g_{l,1:3}) \ge 0.03$).
4. **Gate S4 — Hardware Parity:**
   Compiled H100 `bf16` training throughput at $T = 4,096$ is **`>= 0.93×`** `standard_gqa_rope`, and `CUDAGraph` `T = 1` decode throughput ($B = 32$, `KV = 4,096`) is **`>= 0.95×`**.
5. **Stage-1 → Stage-2 Promotion Rule:**
   Between `helical_gqa_v21` and `split_ema2_linear_gqa`, promote whichever arm achieves lower combined held-out validation NLL (`0.85 * NLL_prose + 0.15 * NLL_code`) provided both clear Gate S2 untouched `32k` retention (`>= 0.60`); if combined NLL differs by `< 0.003` nats, promote `split_ema2_linear_gqa` (`9.0×` smaller recurrent KV state and higher throughput).
