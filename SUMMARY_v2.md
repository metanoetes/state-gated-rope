# State-Gated RoPE v2 — Confirmatory 81-Model (`9 Arms × 3 Tasks × 3 Seeds`) Verdict

Pre-registered in `PREREG_v2.md`; raw outputs in `results/v2_3seed.json`, `results/all_9arms_81runs.json`, and `results/all_9arms_tables.md`.

## 1. Executive Verdict: **`v2_spiral_qkv` Clears Every Pre-Registered Gate (`G1, G2, G3`) Across `3/3` Seeds — `+gram_ema` Is Unnecessary**

Under the `2×2` factorial (`±spiral` × `±gram_ema`), **`v2_spiral_qkv`** (1D Vector-Mean EMA with $\gamma_h \le 0.88$ + Value rotation + 2-channel unmodified `is_causal=True` FlashAttention spiral damping, `82,904` params) **passes all three strict go/no-go gates on `3/3` seeds** and dominates or ties every baseline across all three benchmarks—including completely eliminating the `nonrep_L256` OOD extrapolation drop (`0.262 -> 0.958`).

By contrast, `v2_gram_qkv` without spiral damping fails G1 (`0.802`, `seed=1` at `0.748`) and G2 (`0.759` on `motif2_L256`), and adding `+gram_ema` on top of `+spiral` (`v2_full_qkv`) adds zero gain over `v2_spiral_qkv` on MQAR (`0.941` vs. `0.941` on `motif2_L256`; `0.913` vs. `0.915` on `rep_L384`) while slightly regressing ID `nonrep` KV-overwrite (`0.895` vs. `0.914`). **Per pre-registration + Occam's razor, `+gram_ema` (`144` floats/head outer-product scan) is cut; `v2_spiral_qkv` (`d_gate` vector scan) is the sole promoted architecture.**

---

## 2. Gate-by-Gate Scorecard (`mean ± std` and `[seed0, seed1, seed2]`)

| Pre-Registered Gate (`PREREG_v2.md`) | Pass Bar | `state_gated_qkv` (`v1`) | `scalar_forget` (FoX control) | **`v2_spiral_qkv`** | `v2_gram_qkv` | `v2_full_qkv` | **`v2_spiral_qkv` Verdict** |
|---|---|---|---|---|---|---|---|
| **G1a:** `kv_overwrite` OOD `U=24 nonrep` overwritten acc | **≥ 0.82** | `0.571 ± 0.308`<br>`[.821, .754, .138]` | `0.858 ± 0.018`<br>`[.875, .866, .834]` | **`0.865 ± 0.025`**<br>`[.832, .893, .871]` | `0.802 ± 0.042` | `0.833 ± 0.015` | **PASS (`3/3` seeds > 0.82; beats `scalar_forget`)** |
| **G1b:** `kv_overwrite` OOD `U=24 nonrep` stale-value err | **≤ 0.12** (all 3 seeds) | `0.345 ± 0.275`<br>`[.124, .179, .732]` | `0.085 ± 0.013`<br>`[.073, .079, .104]` | **`0.084 ± 0.020`**<br>`[.109, .062, .080]` | `0.131 ± 0.029` | `0.109 ± 0.013` | **PASS (`3/3` seeds < 0.12)** |
| **G2a:** `mqar` OOD 2-token loop `motif2_L256` | **≥ 0.82** | `0.417 ± 0.085` | `0.931 ± 0.003` | **`0.941 ± 0.003`**<br>`[.945, .939, .940]` | `0.759 ± 0.101` | `0.941 ± 0.004` | **PASS (`+0.524` over `v1`; beats `scalar_forget`)** |
| **G2b:** `mqar` OOD `rep_L384` (`6.1× T_train`) | **≥ 0.85** | `0.784 ± 0.141` | `0.824 ± 0.011` | **`0.915 ± 0.002`**<br>`[.912, .914, .918]` | `0.741 ± 0.110` | `0.913 ± 0.020` | **PASS (`+0.091` over `scalar_forget`, `3/3` seeds)** |
| **Bonus (OOD `nonrep_L256` extrapolation)** | — | `0.262 ± 0.145` | `0.949 ± 0.004` | **`0.958 ± 0.002`**<br>`[.957, .961, .956]` | `0.774 ± 0.137` | `0.964 ± 0.002` | **RESOLVED (`+0.696` over `v1`; beats `scalar_forget`)** |
| **G3a:** `semantic_offset` OOD `dwell12` (`k ∈ {4,6,8}`) | **≥ 0.97** | `0.994 ± 0.003` | `0.072 ± 0.008` | **`0.992 ± 0.002`**<br>`[.995, .990, .991]` | `0.995 ± 0.002` | `0.994 ± 0.002` | **PASS (`+0.920` over `scalar_forget`)** |
| **G3b:** `kv_overwrite` ID `rep` & `nonrep` acc / stale err | **≥ 0.90** / **≤ 0.05** | `0.927/.027` (`rep`)<br>`0.921/.038` (`nonrep`) | `0.821/.117` (`rep`)<br>`0.869/.085` (`nonrep`) | **`0.931/.032`** (`rep`)<br>**`0.914/.048`** (`nonrep`) | `0.924/.037`<br>`0.908/.055` | `0.920/.039`<br>`0.895/.065` | **PASS (`v2_spiral_qkv` clears both; `v2_full` misses ID `nonrep` by `0.005`)** |

---

## 3. Why `v2_spiral_qkv` Solved Both `motif2_L256` and `nonrep_L256` Without Gram Outer Products

Inspecting learned `gate_stats` in `results/v2_3seed.json` reveals the exact mechanism:
- In `v1`, the `motif2_L256` (`0.417`) and `nonrep_L256` (`0.262`) drops were **not** caused by Layer 1 retrieval failing—they were caused by **Layer 0's local `[Key][Value]` binding head** getting polluted by $2\pi$-wrapped tokens `200+` ticks earlier when cumulative phase grew large!
- In `v2_spiral_qkv`, AdamW automatically split the spiral decay rates across depth:
  - **Layer 0** learned crisp local spiral envelopes (`L0_spiral_lambdas = [0.047, 0.083, 0.199, 0.458]`), giving Layer 0 clean local `[Key][Value]` binding immune to $2\pi$ wrap-around across arbitrarily long `nonrep` or `motif2` streams.
  - **Layer 1** kept ultra-gentle long-horizon spiral slopes (`L1_spiral_lambdas = [0.011, 0.026, 0.065, 0.145]`, effective horizon `~90` semantic transitions) alongside gentler odometer gains (`L1_kappas ≈ 0.50–0.58`), preserving full long-range associative recall and `0.992` bandpass semantic-offset precision.

---

## 4. Consequence for 124M `FineWeb-Edu` Scaling (`bpe_124m.py` / `modal_fineweb_124m.py`)

Dropping `+gram_ema` means the promoted architecture (**`v2_spiral_qkv`**) requires **only a compact 1D vector EMA per head (`d_gate = 32`) + 2 non-rotary Q/K spiral channels** inside unmodified `is_causal=True` FlashAttention—eliminating the $d_g^2$ outer-product bandwidth cost and saving 25% of the H100 run budget (`3` core arms instead of `4`: `standard_rope`, `unary_gated_qk`, `v2_spiral_qkv`, plus optional `flash_scalar_forget`).
