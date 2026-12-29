# Pre-Registration: `v0.6.6` Surgical Causal Closure — Missing Static Q/K Factorial Cell, V-Phase Causality, Position-Matched `2k–16k` Interference Isolation, Counterfactual Distant Facts, & Strict 1-Shot Virtual-Sink Abstention

- **Date Locked:** `2026-12-28` (locked prior to all `v0.6.6` code execution and Modal H100 GPU runs)
- **Baseline Commit:** `5e51afa` (`v0.6.5` / `v0.6.4` empirical state)
- **Triggering Audit:** Independent external research review (`7.5/10` — Weak Accept, upgraded from `6.5/10`; `state_gated_rope_v064_review.ipynb`), independently reproducing all `v0.6.4` statistics and identifying four decisive `124M`-scale scientific questions plus one architectural challenge prior to external compute-grant scaling (`350M / 1.2B`):
  1. **Missing `2×2` Factorial Cell (Priority #1):** At `124M`, `(Static Hetero, +V)`, `(Adaptive, +V)`, and `(Adaptive, Q/K-only)` are tested, leaving **`(Static Hetero, Q/K-only)`** missing; additionally, `v0.6.4` calibrated static mean rates on `val_5M.bin` rather than `train_505M.bin`.
  2. **All-Target `16k` vs. `2k` Context Interference & Position-Matched Local Control (Priority #3):** On `v0.6.4`, `Role Q/K scaled` gains `+0.0777` nats (`+0.0824` token-weighted) on distant bigrams (`19.84%`) but loses `-0.0962` nats on the remaining `80.16%` (`-0.0608` nats overall vs. `2k` truncation). We must separate **true distant-token interference** from **position-0 attention-sink / clock-state reset** via position-matched local masking at fixed `T = 16,384` and measure the full `1k / 2k / 4k / 8k / 16k` all-target curve.
  3. **Zero-Adaptation Counterfactual Distant-Fact Intervention (Priority #4):** Observational distant-bigram bucketing selects targets using the ground-truth next token; we add a zero-adaptation counterfactual swap where changing **only** a single fact token `~15,000` tokens back (with bit-identical local `1k` prefix and filler) flips the target answer.
  4. **Direct Causal V-Phase Perturbation (Priority #5):** Freeze exact Q/K attention maps inside trained `Role + V` and perturb/ablate **only** the Value rotation path across distance regimes to directly test OOD Value-side phase decoherence.
  5. **Strict 1-Shot Architectural Challenge (Option C):** Test whether adding an unmodified-FlashAttention-3 **learned zero-value virtual sink** (`k_sink` via existing Dekker `s_bf16` slots, zero rotary oscillation, zero clock decay) + **query-conditioned head consult gate** (`rho_{m,h} = sigmoid(w_h^T x_m + b_h)`) allows `Role Q/K` to abstain on the `80%` routine/non-repeat queries and improve all-target `16k` vs. `2k` NLL.
- **Immutability & Hard Stop Rules:**
  - All frozen confirmatory artifacts (`PREREG.md`, `PREREG_v2.md`, `PREREG_124M_BPE.md`, `PREREG_V06_JACOBIAN_1D.md`, `SCALING_PLAN_350M_1P3B.md`, and all `origin/main` `results/*`) remain 100% untouched (verified by `.agents/skills/verify/scripts/verify_repo.py`).
  - Every pre-registered outcome (positive, partial, or negative) will be reported verbatim in `results/cross_repo_provenance/MANIFEST_V066_ADDENDUM.md` and `paper/main.tex`.
  - **Strict 1-shot stop rule on Option C (`C3`):** Run exactly **one** `seed=0` `500M`-token H100 training run for `split_ema2_rolesplit_qk_sink_60_4`. Do **not** hyperparameter-search at `124M`; regardless of whether `C3` flips all-target `16k vs 2k` positive, log the result honestly and freeze `v0.6.6` for grant submission.

---

## 1. Budget & 3-H100 Parallel Execution Plan (`Hard Cap: $5.00`)

| Job | Scope | Hardware | Est. Time | Est. USD |
|---|---|---|---:|---:|
| **Job 1 (`C1`)** | Eval-only on persisted `124M` checkpoints: `C1a` (Causal V-phase perturbation with frozen Q/K maps), `C1b` (Position-matched `masked_local_2k_at_16k` + `masked_sink4` + `1k/2k/4k/8k/16k` all-target curve), `C1c` (Zero-adaptation counterfactual distant-fact swap `1k..16k`, `n=128` pairs), + H100 CUDA parity check for the new arms | `1× H100 80GB` | ~6 min | `~$0.43` |
| **Job 2 (`C2`)** | Train **`static_hetero_dekker_qk_60_4`** (`seed=0`, `7,630` steps = `500.04M` tok, `d_ff = 3120`, `123,587,472` params), with `12×12` fixed per-head mean rates calibrated strictly on **`train_505M.bin`** (`1.31M` tokens, zero validation contact) from persisted `split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt`, plus full unified eval + `B1a` + `C1b` + `C1c` | `1× H100 80GB` | ~22 min | `~$1.58` |
| **Job 3 (`C3`)** | Strict 1-shot train **`split_ema2_rolesplit_qk_sink_60_4`** (`seed=0`, `7,630` steps = `500.04M` tok, parameter-matched `< 0.02%` vs. `standard_rope`): `split_ema2_rolesplit_qk_60_4` + unmodified-FA3 `(T+1)` zero-value 14-bit virtual sink (`b_h` via Dekker `s_bf16` channels `61,63`) + query-conditioned per-head consult gate (`rho_{m,h}`), plus full unified eval + `B1a` + `C1b` + `C1c` + sink/consult gate X-ray | `1× H100 80GB` | ~24 min | `~$1.72` |
| **Total** | **3× H100 Parallel** | `3× H100` | **~24 min wall** | **`~$3.73`** |

---

## 2. Exact Methodological Specifications & Pre-Registered Interpretation Rules

### `C2` — Missing `2×2` Factorial Cell (`static_hetero_dekker_qk_60_4`, `seed=0`)
- **Architecture:** Exact mirror of `static_hetero_dekker_60_4` (`123,587,472` params, `d_ff = 3120`, `3120 % 16 == 0`) with Value rotation and post-SDPA output rotation disabled (`v_rot_on = False`).
- **Zero-Leakage Calibration:** Extract `(12, 12)` per-head mean tick rates $\bar{g}_{l,h}$ from persisted `split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt` over `40` batches × `32 × 1024` (`1.31M` tokens) drawn strictly from **`train_505M.bin`** (offset `0`), verifying `0` drift in `static_rates` after training.
- **Two-Sided Decision Outcomes (Reported Verbatim):**
  - **Outcome `C2-Dynamic`:** `split_ema2_rolesplit_qk_60_4` beats `static_hetero_dekker_qk_60_4` by **`>= +15 pp`** on `16k` frozen-clock untouched recall (prose & boilerplate) AND by **`>= +0.03` nats** on unadapted `16k` distant-bigram `trunc2k - intact` / `mismatch - intact` (and counterfactual `C1c` `16k` log-odds) $\implies$ **Event-driven dynamic clocks are causally separated from both static multi-timescale heterogeneity and Value rotation.**
  - **Outcome `C2-Static`:** `static_hetero_dekker_qk_60_4` reaches within `< 15 pp` of `split_ema2_rolesplit_qk_60_4` on `16k` untouched recall AND matches its distant-bigram / counterfactual utilization $\implies$ **Static heterogeneous Q/K damping accounts for most of the `16k` retrieval win, and adaptive gating's primary value narrows to repetition/pause compression and speech normalization** (updating `SCALING_PLAN_ADDENDUM_V066.md` accordingly before `350M/1.2B` compute spend!).

### `C1a` — Direct Causal Value-Phase Perturbation (Frozen Q/K Maps)
- **Model:** Persisted `split_ema2_rolesplit_60_4_124m_7630steps_s0.pt` (trained with V-rotation ON), audited on the `n = 64` `16k` documents (final `1,024` target tokens, `65,536` total) and `T = 1,024` in-distribution slice.
- **Sanity Parity Gate:** Exact chunked attention-replay path under `mode = "intact"` must agree with unmodified `model(x)` to `< 2e-3` nats (`bf16`) on both `all_target` and `distant_only_bigram`.
- **Interventions (Q/K attention maps $\alpha_{m,n}$ held 100% bitwise frozen across all 12 layers):**
  1. `intact`: exact $R(C_m) \sum_n \alpha_{mn} R(-C_n) v_n$.
  2. `vrot_off_all`: replace $R(\Delta C_{mn})$ with $I$ everywhere (tests whether ID `T=1k` depends on V-rotation).
  3. `vrot_off_vault_only`: disable V-rotation ONLY on vault heads `h ∈ {0, 1, 2}` (keeps `h ∈ {3..11}` intact).
  4. `vphase_jitter_distant` ($\sigma \in \{0.25, 0.5, 1.0, \pi\}$ rad): add zero-mean phase noise $\delta\phi \sim \mathcal{N}(0, \sigma^2)$ ONLY to Value rotations of **distant keys** ($n < 14,336$) while keeping Q/K attention weights and local keys ($n \ge 14,336$) bitwise unchanged.
  5. `vphase_jitter_local` ($\sigma = 1.0$ rad): matched local-key Value phase noise control.
- **Pre-Registered Prediction (`C1a`):** Under frozen Q/K maps, `vrot_off_all` degrades `1k` ID NLL substantially (proving trained V-rotation reliance), while `vphase_jitter_distant` monotonically degrades `distant_only_bigram` intact NLL and erases the `mismatch - intact` distant-prefix advantage with near-zero impact on `local_or_novel`—directly isolating Value-path phase coherence as causal for distant content recovery.

### `C1b` — Position-Matched Local-Mask Control & `1k–16k` All-Target Curve
- **Evaluated Models:** `standard_rope_s0`, `standard_rope_static_yarn_s0`, `fox_dekker_scalar_s0`, `fixed_spiral_62_2_s0`, `split_ema2_rolesplit_60_4_s0`, `static_hetero_dekker_60_4_s0`, `split_ema2_rolesplit_qk_60_4_s0` (raw & `+vm`), plus new `C2` (`static_hetero_dekker_qk_60_4_s0`, raw & `+vm`) and `C3` (`split_ema2_rolesplit_qk_sink_60_4_s0`, raw & `+vm`).
- **Conditions (all scoring the exact same final `1,024` tokens of the `n = 64` `16k` docs):**
  - Multi-horizon truncation curve: `trunc_1k`, `trunc_2k`, `trunc_4k`, `trunc_8k`, `intact_16k`, `mismatched_16k`.
  - **Position-matched fixed-`16k` local masks (exact `16k` clocks & positions, ZERO position reset):**
    - `masked_local_2k_at_16k`: exact block-causal split masking `n < 14,336` for all `m >= 14,336` across all 12 layers via native FA3 (`is_causal=True`).
    - `masked_sink4_local_2k_at_16k`: identical, keeping initial sink tokens `n ∈ [0, 4)` visible to `m >= 14,336`.
- **Decomposes `trunc_2k - intact_16k` into:** (i) clock/position-reset & numerical drift (`trunc_2k - masked_local_2k_at_16k`), (ii) attention-sink restoration (`masked_local_2k_at_16k - masked_sink4_local_2k_at_16k`), and (iii) **pure distant-14k-token net effect at fixed `16k` coordinates** (`masked_local_2k_at_16k - intact_16k`).

### `C1c` — Zero-Adaptation Counterfactual Distant-Fact Intervention (`n = 128` Paired Trials, `1k..16k`)
- **Protocol:** Embed a single factual sentence at distant token offset `~128` inside real disjoint `FineWeb-Edu` filler (`T ∈ {1024, 2048, 4096, 8192, 16384}`), followed by a bit-identical final `1,024`-token local prefix ending in a natural recall cue. Create paired contexts `(ctx_A, ctx_B)` differing **only** in the single-BPE-token answer word (`val_A` vs. `val_B`, symmetric across 128 distinct `(entity, val_A, val_B)` pairs, verified absent from filler and local context).
- **Endpoints:** Zero-adaptation paired counterfactual log-odds flip $\Delta_{\mathrm{cf}}$ (`mean ± SE`, two-sided paired $t$-test), 2-way accuracy (`50%` chance), and `masked_local_2k_at_16k` sanity check verifying $\Delta_{\mathrm{cf}} \equiv 0.0000$ when the distant fact is masked.

### `C3` — Strict 1-Shot Virtual-Sink + Query Consult Gate (`split_ema2_rolesplit_qk_sink_60_4`, `seed=0`)
- **Architecture:** `split_ema2_rolesplit_qk_60_4` plus:
  1. **Unmodified-FA3 `(T+1)` zero-value 14-bit virtual sink:** Prepend dummy query `0` (discarded post-SDPA), zero value `v_sink = 0`, and sink key `k_sink = [0..0, 0, u_hi, 0, u_lo]` where $u = (\sqrt{d_{\mathrm{head}}}/s_{\mathrm{bf16}}) b_h$ (`12` learned scalars/layer, initialized `b_h = 0.0`), giving exact dot product $\langle q_m, k_{\text{sink}}\rangle/\sqrt{d} \equiv b_h$ with zero rotary oscillation and zero Dekker clock decay inside `F.scaled_dot_product_attention(..., is_causal=True, attn_mask=None)`. Supports optional zero-retrain inference scaling `sink_log_scale` adding $+\log\max(1, T / T_{\mathrm{train}})$ to vault-head `b_h` (`h < n_vault`).
  2. **Per-head query consult gate:** $\rho_{m,h} = \sigma(w_{\text{consult},h}^\top x_m + b_{\text{consult},h})$ (`b_init = +2.0`, `sigmoid(2.0) = 0.881`), multiplying each head's post-SDPA output before `o_proj`. Total parameters matched to `< 0.02%` via `compute_matched_dff`.
- **Pre-Registered Promotion / Stop Criteria (`C3`):**
  - **Promote to `350M` Stage-1:** `C3` (raw, `+vm`, or `+vm+sink_log_scale`) achieves **all-target `trunc_2k - intact_16k >= 0.000` nats** OR cuts `local_or_novel` `16k vs 2k` degradation by **`>= 50%`** relative to `Role Q/K scaled` (`-0.0827 → >= -0.041`) while maintaining `>= 85%` of `Role Q/K scaled`'s distant-bigram gain (`>= +0.066` vs `2k`), `>= 80%` `16k` prose untouched recall, and `5M` FW NLL within `+0.005` nats of `Role Q/K` (`<= 3.461`).
  - **Otherwise (Strict 1-Shot Stop):** Report the exact `C3` result and sink/consult gate X-ray verbatim as a clean diagnostic boundary on `T_train = 1024` OOD dilution, and do **not** run additional `124M` sink tuning.
