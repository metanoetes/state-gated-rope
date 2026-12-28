# Scaling Protocol Addendum (`v0.6.2`): Reviewer-Closure Baselines, Wall-Clock Matching, & Locked Primary Endpoints

- **Date:** `2026-12-28`
- **Parent Frozen Plan:** [`SCALING_PLAN_350M_1P3B.md`](SCALING_PLAN_350M_1P3B.md) *(remains 100% untouched per Gate 1 frozen-confirmatory integrity)*
- **Purpose:** Lock in the additional head-to-head baselines, compute-matching controls, and anti-multiplicity evaluation rules required to close every peer-review blocker once `350M` (`8B` tok, `~24 tok/param`) and `1.2B` (`28B` tok, `~24 tok/param`) Chinchilla compute lands.

---

## 1. Priority Head-to-Head Baselines Added for Stage 1 (`350M` GQA, `d_head = 128`, `T_train = 4,096`)

In addition to the 4 core frozen arms in `SCALING_PLAN_350M_1P3B.md` (`standard_gqa_rope`, `fox_dekker_gqa`, `split_ema2_linear_gqa`, `helical_gqa_v21`, all strictly parameter-matched to `334.68M` with `d_ff % 16 == 0`), Stage 1 includes five targeted controls:

| Control Arm | What It Isolates | Compute / Match Rule |
|---|---|---|
| **`standard_gqa_rope` (Wall-Clock Matched)** | Directly resolves the `124M` Gate-B4 wall-clock gap: trained for **identical H100/TPU wall-clock seconds** as the winning helical arm on its own dedicated cosine schedule (expect `+2%–5%` tokens at `0.95×–0.98×` GQA parity). | Equal wall-clock time (`≥8.0B` tokens) |
| **`fixed_dekker_gqa` ($g_t \equiv 1$ + V-rot + `124+4` Dekker)** | Cleanly separates **fixed-clock helical far-mass control** from the **adaptive semantic clock** at Chinchilla scale on both `64k` LM perplexity and zero-shot `RULER` / `LongBench` recall. | `8.0B` tokens, matched params |
| **`gape_gqa` (`GAPE`; Ali et al., `arXiv:2605.10414`)** | Head-to-head comparison against 2-coordinate rank-2 FlashAttention biases on fixed-index RoPE (testing whether adaptive semantic clocks + Value rotation + 14-bit Dekker splitting outperform fixed-index query/key gating at `16k–64k`). | `8.0B` tokens, matched params |
| **`dape_gqa` (`DAPE`; Zheng et al., `arXiv:2405.14722`) & `selective_rope_gqa` (Movahedi et al., 2026)** | Priority data-adaptive positional bias and input-dependent rotary angle controls (explicitly noting `DAPE`'s bias-matrix throughput cost vs. unmodified FlashAttention-3). | `8.0B` tokens, matched params |
| **`irope_3to1_gqa` (`3:1` RoPE:NoPE, implemented in `train_gqa_scale.py`)** | Confirms whether global-RoPE `3:1` interleaving continues to collapse under streaming `16k–64k` at Chinchilla `d_head = 128`. | `8.0B` tokens, matched params |

---

## 2. Locked Primary Endpoint, Untouched Test Shard, & Multiplicity Control

To eliminate post-hoc arm selection and shared-validation overfitting:

1. **Single Locked Primary Candidate & Strictly Untouched Test Shard:**
   - Architecture selection between `split_ema2_linear_gqa` (default locked candidate following the `127M` `85/15` pre-flight) and `helical_gqa_v21` uses **only** the `85/15` validation shard per `SCALING_PLAN_350M_1P3B.md §4`.
   - All final headline metrics are reported **once** on a **strictly locked, never-inspected held-out test shard** (`10M` FineWeb-Edu + `5M` Python code drawn disjointly beyond the training stream) plus standard zero-shot benchmarks.
2. **Standard Zero-Shot Long-Context Benchmarks Replacing Custom 400-Step Probes:**
   - **RULER (`4k, 8k, 16k, 32k, 64k`)**: S-NIAH, MK-NIAH, MV-NIAH, Variable Tracking (VT), and Common/Frequent Words Extraction (CWE/FWE) evaluated 100% zero-shot with zero format-alignment fine-tuning.
   - **LongBench** (retrieval, multi-doc QA, code completion subsets) + standard short-context **WikiText-103, LAMBADA, HellaSwag, ARC-Easy/Challenge, PIQA**.
3. **Replication & Multiplicity Correction:**
   - Stage 1 primary comparisons (`standard_gqa_rope` wall-clock-matched, `fixed_dekker_gqa`, `gape_gqa`, `fox_dekker_gqa`, and locked `split_ema2_linear_gqa`) run **`≥3` seeds** (up to `5` seeds if TRC `v5e-64` lands).
   - All secondary pairwise hypothesis tests against baselines apply **Holm–Bonferroni step-down multiplicity correction** ($\alpha = 0.05$) with pre-registered primary endpoints:
     - **Primary Endpoint 1 (Compute Efficiency):** Locked-test combined `85/15` NLL vs. **wall-clock-matched** `standard_gqa_rope`.
     - **Primary Endpoint 2 (Streaming Long-Context Memory):** Zero-shot `RULER` `16k/32k` composite score (and VT overwrite vs. MK-NIAH untouched recall) vs. `standard_gqa_rope`, `fixed_dekker_gqa`, `fox_dekker_gqa`, and `gape_gqa`.
