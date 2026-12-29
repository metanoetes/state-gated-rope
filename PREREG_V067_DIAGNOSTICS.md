# Pre-Registration: `v0.6.7` Zero-Retrain Mechanistic Closure — Counterfactual Preference Calibration, Entity-Binding Controls, FP32 Masked Sanity, & Direct Vault Attention-Mass Intervention

- **Date Locked:** `2026-12-29` (locked prior to all `v0.6.7` Modal H100 execution)
- **Baseline Commit:** `45431f0` (`v0.6.6` empirical state)
- **Triggering Audit:** Independent external research review (`8.0/10` — Accept with revisions, upgraded from `7.5/10`; `state_gated_rope_v066_review.ipynb`), independently reproducing all `v0.6.6` JSON measurements to `< 1e-6` and identifying two high-leverage zero-retrain diagnostic gaps (Priorities #1 and #2) plus seven manuscript/statistical refinements prior to `350M/1.2B` compute-grant scaling:
  1. **Counterfactual Signal-vs.-Decision Separation (`D1a`):** At `T = 16,384`, `Role Q/K (+vm)` responds in the right direction on `120/128` (`93.75%`) trials ($\Delta_{\text{cf}} = +0.1656$), yet achieves only `52.34%` side accuracy (`6/128` both-way correct) because context-invariant preference $|b|$ dominates $d$ on `114/128` pairs. Subtracting an **independent unlabeled neutral context** $s(X_0)$ (without estimating $b$ from $X_A, X_B$) directly tests whether the weak `16k` output signal translates into calibrated two-way decisions.
  2. **Full-Filler Cleanliness, Document Clustering, & Cross-Model Paired Inference (`D1a`):** Enforce answer-token absence across the **entire** `16,384`-token document (not only the final `1,024` tokens), save raw per-trial `(doc_idx, s_A, s_B, s_0)` vectors so **64-document clustered SE/t/p** and **exact paired cross-model tests** (`Role Q/K +vm` vs. `Static YaRN`, `Static Q/K`, `Role+V`) are computed directly.
  3. **Entity-Binding vs. Bag-of-Words Copying (`D1b`):** Test paired two-entity swaps (`ent_1 -> A, ent_2 -> B` vs. `ent_1 -> B, ent_2 -> A`, where *both* candidate tokens appear at offset `128` in *both* contexts) under both matched and zero-overlap paraphrased query cues.
  4. **FP32 & Clock-Rebased Masked Control Closure (`D1c`):** Resolve `v0.6.6`'s `0.0078125` (`1 bf16 ULP`) masked-local residual by testing all four combinations of `{bf16, fp32} × {raw cumsum clock, clock rebased at local_start}` on `n = 64` unique documents at `T = 16,384`.
  5. **Direct Vault Attention-Mass Measurement & Head-Selective Causal Masking (`D2a` & `D2b`):** Directly measure per-layer, per-head distant attention mass (`n < 14,336`) split by `distant_only_bigram` vs. `non_bigram_complement`, and causally intervene on Vault heads (`0:3`) vs. Non-Vault heads (`3:12`) via head-selective `Mask2k` and a continuous vault distant-logit bias sweep ($\delta \in \{0, -1, -2, -4, -\infty\}$) to directly test Remark 1 (vault softmax dilution).
- **Immutability & Hard Budget Cap:**
  - Zero retraining (`0` new `124M` training runs; respects `PREREG_V066_CLOSURE.md` 1-shot stop rule).
  - All frozen confirmatory artifacts (`PREREG*.md`, `SCALING_PLAN_350M_1P3B.md`, and all `origin/main` `results/*`) remain 100% untouched (verified by `.agents/skills/verify/scripts/verify_repo.py`).
  - Hard Modal GPU budget cap: **`$1.50`** (`1× H100 80GB`, expected ~5–8 min, `~$0.35–$0.60`).
  - Every pre-registered outcome (positive, null, or mixed) will be reported verbatim in `results/cross_repo_provenance/MANIFEST_V067_ADDENDUM.md` and `paper/main.tex`.

---

## 1. Exact Pre-Registered Protocols & Interpretation Rules

### `D1a` — Independent Neutral-Prompt Counterfactual Calibration (`n = 128` pairs, `n = 64` docs, `T ∈ {1k, 2k, 4k, 8k, 16k}`)
- **Suite Construction:** For each trial `ti ∈ [0, 128)` (`doc_idx = ti % 64`), select `(val_a, val_b)` from the 32 verified single-BPE-token candidates subject to **strict absence from the entire 16,384-token document** `doc[:16384]` (eliminating any filler overlap at all horizons).
- **Four Contexts per Pair:**
  1. `X_A`: `"\nNote: The assigned code word for{ent} is{val_a}.\n"` at offset `128`, query `"\nReminder: The assigned code word for{ent} is"` at tail.
  2. `X_B`: identical except `val_b`.
  3. `X_0_neutral`: identical token length with neutral non-answer token `" pending"` (`"\nNote: The assigned code word for{ent} is pending.\n"`).
  4. `X_0_nobind`: identical sequence length with **no assignment sentence** (raw untouched document tokens at offset `128`).
- **Endpoints (computed from saved raw per-trial arrays `s_a, s_b, s_0_neutral, s_0_nobind`):**
  - Raw: $\Delta_{\text{cf}} = (s_A - s_B)/2$, `side_acc`, `both_way_acc`, `delta_positive_frac`, with **both** trial-level (`n = 128`) and **document-clustered (`n = 64` cluster means)** SE, $t$, and two-sided $p$.
  - Independent Neutral-Calibrated: $s'_A = s_A - s_0$, $s'_B = s_B - s_0$ (reported separately for `X_0_neutral` and `X_0_nobind`); `cal_side_acc`, `cal_both_way_acc`.
  - Exact Paired Cross-Model Comparisons (`Dynamic vm` vs. `Static YaRN`, `Static Q/K vm`, `Dynamic+V`, `C3 vm`; `Dynamic raw` vs. `Dynamic+V`): 64-doc clustered paired $t$-test on $\Delta_{\text{cf}}$ and exact McNemar test on raw and calibrated `both_way_acc`.
- **Two-Sided Decision Rule (`D1a`):**
  - **Outcome `D1a-Calibrated`:** Subtracting independent $s(X_0)$ raises `Role Q/K (+vm)` `16k` calibrated two-way accuracy to **`>= 75%` side (`>= 50%` both-way)** while `Static Q/K` and `FoX` remain near chance (`~50%` side / `< 5%` both-way) $\implies$ **Weak `16k` distant evidence is genuinely recoverable at the output layer once uncalibrated context/token prior bias $b$ is removed.**
  - **Outcome `D1a-NoiseLimited`:** Independent neutral calibration yields `< 75%` side (`< 50%` both-way) $\implies$ **Even after removing baseline prior bias, distant evidence at `16k` remains SNR-limited (requiring stronger remote separation or longer training horizon).**

### `D1b` — Two-Entity Distractor Swaps & Paraphrased Query Cue (`n = 128` pairs, `T ∈ {1k, 2k, 4k, 8k, 16k}`)
- **Protocol:** Place two assignments at offset `128` (`ent_1` and distinct `ent_2`, balanced order across even/odd trials): `X_A` assigns `(ent_1 -> val_a, ent_2 -> val_b)`, `X_B` assigns `(ent_1 -> val_b, ent_2 -> val_a)`, and `X_0_neutral` assigns `(ent_1 -> pending, ent_2 -> unknown)`. Because *both* `val_a` and `val_b` appear in *both* `X_A` and `X_B`, pure unigram/presence copying produces $\Delta_{\text{cf}} \equiv 0$.
- **Two Query Cues:** (1) `matched_cue` (`"\nReminder: The assigned code word for{ent_1} is"`) and (2) `paraphrased_cue` (`"\nQuestion: What secret label belongs to{ent_1}? Answer:"`, zero content-word overlap).
- **Evaluated Models:** `standard_rope_static_yarn_s0`, `fox_dekker_scalar_s0`, `static_hetero_dekker_qk_60_4_vault_mscale_s0`, `split_ema2_rolesplit_qk_60_4_s0`, `split_ema2_rolesplit_qk_60_4_vault_mscale_s0`, and `split_ema2_rolesplit_qk_sink_60_4_vault_mscale_s0`.

### `D1c` — Exact FP32 & Clock-Rebased Masked Control (`n = 64` unique docs at `T = 16,384`)
- **Model:** `split_ema2_rolesplit_qk_60_4` (`+vm`), evaluated under `masked_local_2k_at_16k` (`local_start = 14,336`) across all 4 cells: `bf16_raw_clock`, `fp32_raw_clock`, `bf16_rebased_clock`, `fp32_rebased_clock` (where `rebased` subtracts `clock[:, :, local_start:local_start+1]` inside the local `[14336, 16384)` block to isolate constant-offset $\Delta C$ rounding from EMA boundary state).
- **Pre-Registered Pass Criterion:** `fp32_rebased_clock` achieves `max_abs_delta_cf < 1e-5` (proving zero information leakage across the `14,336` mask boundary), and comparing `fp32_raw_clock` vs. `bf16_raw_clock` isolates `bf16` ULP quantization induced by the constant prefix $\Delta C$ shift.

### `D2a` & `D2b` — Direct Vault Attention-Mass Measurement & Head-Selective Causal Masking (`n = 64` `16k` docs)
- **Models:** `split_ema2_rolesplit_qk_60_4_s0` (raw & `+vm`), `split_ema2_rolesplit_qk_sink_60_4_s0` (`+vm`), `split_ema2_rolesplit_60_4_s0`, `static_hetero_dekker_qk_60_4_s0` (`+vm`), and `fox_dekker_scalar_s0`.
- **`D2a` Measurement:** Exact `fp32` softmax over all `16,384` keys for the `1,024` scored queries (`m ∈ [15360, 16384)`) across all 12 layers × 12 heads, recording mean distant mass $\sum_{n<14336}\alpha_{m,n}$, max distant weight $\max_{n<14336}\alpha_{m,n}$, and virtual-sink mass (for `C3`), separately for `distant_only_bigram` (`19.84%`) vs. `non_bigram_complement` (`80.16%`), and parity-verified against native `model(x)` (`< 2e-3` nats).
- **`D2b` Head-Selective Causal Interventions (at fixed `T = 16,384`, zero position reset):**
  1. `intact_16k`
  2. `mask_all_heads` (all 12 heads masked to `[14336, 16384)`)
  3. `mask_vault_only` (only heads `0:3` masked to `[14336, 16384)`; heads `3:12` attend to full `16k`)
  4. `mask_nonvault_only` (only heads `3:12` masked to `[14336, 16384)`; heads `0:3` attend to full `16k`)
  5. **Continuous Vault Distant-Logit Attenuation Sweep (on `Role Q/K +vm` & `Role Q/K raw`):** Add scalar bias $\delta \in \{-1.0, -2.0, -4.0\}$ strictly to distant keys `n < 14,336` of vault heads `0:3` for local queries `m >= 14,336` across all 12 layers, mapping the exact dose-response trade-off between distant-bigram benefit and non-bigram interference.
- **Two-Sided Decision Rule (`D2b`):**
  - **Outcome `D2b-VaultDominated`:** On `Role Q/K (+vm)`, `mask_vault_only` accounts for **`>= 80%`** of both the `mask_all_heads` distant-bigram loss AND the `mask_all_heads` non-bigram interference recovery, while `mask_nonvault_only` changes both by `< 0.015` nats $\implies$ **Direct causal confirmation of Remark 1 (vault heads dominate both distant access and distant dilution, validating vault-only split-stream normalization as the clean next architectural lever).**
  - **Outcome `D2b-Distributed`:** Non-vault heads (`3:12`) account for `> 20%` of the non-bigram penalty $\implies$ **Interference is distributed across head roles and vault-only split-stream normalization would be insufficient alone.**
