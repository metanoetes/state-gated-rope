# Pre-Registration: Phase 3a Scout (`state-gated-rope` v0.7.0-scout)

**Date:** 2026-12-29  
**Budget Cap:** **\$6.50** hard cap (~**\$5.80** expected: 4 parallel 124M / 500M-token H100 runs + full `16k` `C1b`/`D1a`/`D2a` audit)  
**Purpose:** High-information Seed-0 decision gate before committing ~\$20–\$25 to a full 3-seed Phase 3 grid.

---

## 1. Hypotheses & Motivation

Prior `v0.6.7` diagnostics (`results/v067_vault_attention_audit.json`, `results/v067_counterfactual_calibration.json`) established two key facts on `split_ema2_rolesplit_qk_60_4` (`+vm`):
1. At `T = 16,384`, `16k` improves distant-repeat bigrams (`-0.0826` nats vs. `2k` truncation) yet lags `2k` overall (`+0.0606` nats; `Mask2k` gap `-0.0450`).
2. Direct `12×12` attention-mass audits (`D2a/D2b`) showed `vault_mscale` cut designated vault (`h=0..2`) net interference `7.3×` (`-0.0436 → -0.0060`), while **unfloored non-vault heads (`h=3..6`, especially deep linear `L2–L11` with `eps = None` and soft `lambda_init ∈ [0.0018, 0.0068]`)** drifted into unscaled "shadow vaults" (`dist_mass = 0.18–0.58`), carrying **`80.5%`** (`-0.0362 / -0.0450`) of remaining fixed-`16k` interference.

Separately, external referee review identified two gaps:
- Missing direct comparator: **Selective RoPE + FoX** (Movahedi et al., ICLR 2026, `arXiv:2511.17388`, Section 4.3 & Table 2, specifically the winning `FoX + Selective RoPE + phase gate` variant).
- Asymmetric `2×2` cell calibration: `Static +V` (`B2`) was val-calibrated whereas `Static Q/K` (`C2`) was strictly train-calibrated.

---

## 2. Locked 4-Arm Seed-0 Scout Matrix (`124M`, `500M` FineWeb-Edu tokens, `T_train = 1024`, `seed = 0`)

All 4 arms share the exact `ScaleLMConfig` (`12L, d=768, H=12, d_head=64`, GPT-2 BPE `V=50304`, `7,630` steps × `65,536` tok/step = `500.0M` tokens, AdamW `lr=6e-4 -> 6e-5`, `200`-step warmup, `bf16` + `torch.compile`, strictly parameter-matched `< 2e-4` spread vs. `123.59M` `standard_rope`):

1. **`split_ema2_rolesplit_qk_p2floor_60_4`** *(3 vaults + Proposition-2 structural non-vault floor)*:
   - `L0–L1` EMA (`v21_rolesplit_qk_p2floor_60_4`) + `L2–L11` linear (`unary_rolesplit_qk_p2floor_60_4`), Q/K-only (`V`-rot OFF).
   - Vault heads `h = 0..2` (`25%`): zero floor ($\varepsilon_h \equiv 0$), unfloored $\lambda_h = \mathrm{softplus}(\eta_h)$ initialized log-linearly on `[0.0005, 0.0012]`.
   - Non-vault heads `h = 3..11` across **all 12 layers**: structural minimum clock floor $\varepsilon_{\min, h} \in [0.15, 0.55]$ ($\varepsilon_h = \varepsilon_{\min, h} + (1 - \varepsilon_{\min, h})\sigma(\text{eps\_logit}_h)$) AND structural minimum decay floor $\lambda_{\min, h} \in [0.012, 0.060]$ ($\lambda_h = \lambda_{\min, h} + \mathrm{softplus}(\eta_h)$), guaranteeing worst-case $\lambda_h \varepsilon_h \ge 0.0018/\text{tok}$ (`exp(-3.69) = 0.025` at lag `2048` even at minimum tick rate).
2. **`split_ema2_rolesplit_qk_p2floor_2v_60_4`** *(2 vaults + Proposition-2 structural non-vault floor)*:
   - Identical to Arm 1 with `n_vault_heads = 2` (`h = 0..1`, `16.7%`, $\lambda_{\text{init}} \in [0.0004, 0.0008]$) and `10` Proposition-2 floored non-vault heads (`h = 2..11`).
3. **`selective_rope_fox_dekker_60_4`** *(Faithful ICLR 2026 `FoX + Selective RoPE + phase gate`)*:
   - Direct port of `timurcarstensen/selective-rope` (`modules/rotary.py` + `configs/language_modeling/model/position_embedding/selective_rope.yaml`, winning Table 2 FoX variant `use_gate=True`): per-head `L2`-normalized input → low-rank `phi_proj` (`rank=32`) → causal depthwise `Conv1d(k=4)` → standard sigmoid `phase_gate` → `cumsum` × RoPE `inv_freq` (`base=10000.0`) on `60` rotary Q/K channels, paired with authentic FoX forget gate `softplus(-fox_gate(x))` packed to exact 14-bit Dekker in channels `60:64` inside unmodified FlashAttention-3.
4. **`static_hetero_dekker_60_4` (train-calibrated)** *(Symmetry closure for `2×2` Static +V)*:
   - Calibrates `12×12` static rates strictly from persisted `split_ema2_rolesplit_60_4_124m_7630steps_s0.pt` on `train_505M.bin` (`40 × 32 × 1024 = 1.31M` training tokens, zero validation contact), matching `C2`'s exact protocol, saved under a non-overwriting filename (`static_hetero_dekker_60_4_traincal_124m_7630steps_s0.pt`).

---

## 3. Pre-Registered Evaluation Battery & Go/No-Go Gates

Every arm is evaluated unprobed on:
- `5M` FineWeb-Edu Val NLL/PPL, `WT-103` Test PPL, `LAMBADA` OpenAI PPL/Acc, `Python 2M` All & `>=12`-indent PPL,
- `n=64` `16k` single-doc `Q4` NLL (raw & `+vm`),
- **`C1b` (`1k..16k` + `Mask2k`):** `all_target`, `distant_only_bigram`, and `non_bigram_complement` (`2k - 16k` and `Mask2k - 16k`, doc-paired `t` and `p`),
- **`D1a` (`n=128` full-`16k`-clean counterfactual pairs):** raw, `X_0_neutral`-calibrated, and `X_0_nobind` side/both-way accuracy + `Delta_cf`,
- **`D2a` (`12×12` distant attention-mass matrix):** per-head distant mass at `16k` (`all_target`, `distant_only_bigram`, `non_bigram_complement`).

### Locked Go/No-Go Gates for Full 3-Seed Phase 3 (~\$20–\$25)
- **Gate `P3A-1` (Shadow-Vault Elimination):** Mean `16k` `dist_mass` on non-vault heads (`h = n_vault..11`, averaged over `L0..L11`) drops from `0.171` (`Role-Split QK +vm`) to **`< 0.020`** on at least one `p2floor` arm.
- **Gate `P3A-2` (Aggregate `2k → 16k` Interference Closure):** Best `p2floor` arm (raw or `+vm`) cuts `all_target` `2k - 16k` penalty by **`>= 65%`** vs. `-0.0606` (i.e., `2k - 16k >= -0.021` nats; target `>= 0.000` net win) **while retaining** `distant_only_bigram` `2k - 16k >= +0.040` nats AND `D1a` neutral-calibrated `16k` both-way accuracy **`>= 50.0%`**.
- **Gate `P3A-3` (`Selective RoPE + FoX` Separation):** Best `p2floor` arm matches or beats `selective_rope_fox_dekker_60_4` on `5M` FW NLL (within `0.005` nats) AND beats it by **`>= +15 pp`** on `D1a` neutral-calibrated `16k` both-way accuracy (and positive margin on `16k` distant bigrams).
- **Gate `P3A-4` (Train-Calibrated `Static +V` Consistency):** `static_hetero_dekker_60_4` (train-cal) completes with `0` NaNs and collapses below **`20%`** on `D1a` neutral-calibrated `16k` both-way accuracy.

**Decision Rule:** Proceed to full 3-seed Phase 3 **only if `P3A-1`, `P3A-2`, and `P3A-3` ALL PASS**. Otherwise, stop at **\$5.80**, archive all 4 scout results honestly, and proceed directly to diagnostic TMLR framing.
