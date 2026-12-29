# State-Gated RoPE

> **Research Portfolio Map (`Dec 2026`, MIT License — Two-Branch Open-Science Suite):**
> - **Branch 1A — 1D Abelian $SO(2)$ Event Clocks (this repo, `v0.6.10`):** `State-Gated RoPE` — 1D causal event-clock phase transport + `Q/K`/(optional `V`) rotation (`20.6B` total LM tokens across `41` runs: `28 × 124M` FineWeb `14.1B` + `4 × 127M` prose+code `2.0B` + `9 × 124.8M` speech `4.5B`; asymmetric four-cell `124M` Static/Adaptive × Q/K/+V ablation grid + frozen-Q/K causal V-phase perturbation + position-matched `1k–16k` masking + neutral-calibrated counterfactual distant-fact recall & two-entity binding audit + exact `0.0` independent-cumsum masked-control closure + direct `12×12` vault attention-mass intervention + 1-shot FA3 virtual-sink/consult-gate probe + live H100 FA3 2-ch vs. 4-ch Dekker audit + `OLMo-2-1B` RoPE lock-in proof + prepared CPU/`interpret=True`-verified TPU JAX/Pallas harnesses [`jax_gqa_v21.py`](state_gated_rope/jax_gqa_v21.py) & Non-Abelian [`jax_graded_gqa_128.py`](state_gated_rope/jax_graded_gqa_128.py); no TPU training results logged yet).
> - **Branch 1B — 2D+T Video Event Clocks & Physical KV Eviction ([`helical-mrope`](https://github.com/metanoetes/helical-mrope), `v2.1.0`):** `Helical M-RoPE` — causal `2D+T` event-clock indexing & zero-mask physical KV eviction (`82M–197M` `DROID`, moving wrist-cam `berkeley_rpt`, and `BAIR`; complete 3-seed `2×2×2` `Clock × Decay × Bias` factorial, strictly command-conditioned `DROID`, compressed-`t_pos` frame-dedup closure, decay-free 2-channel key-bias `event_evict_2ch_2tier_w4` + `2ch+2NoPE` ablation, `10%–17%` live KV, same-container timing + exact-parity H100 `65.5k` streaming `CUDAGraph` decode; 9-page camera-ready `v2.1` + archival report).
> - **Branch 2 — Non-Abelian $SO(3)\oplus 1$ Moving-Frame Gauge Sequence Models ([`gauge-sequence-models`](https://github.com/metanoetes/gauge-sequence-models), `v1.1.0`):** Unified flagship combining $O(T)$ `Gauge-RoPE` (unmodified FlashAttention/SDPA) and $O(1)$ `Gauge-GDN` (two-sided moving-frame conjugation inside unmodified FLA `chunk_gated_delta_rule`) under one fused 3-level Triton quaternion engine (`half_angle` `quat_exp` / `quat_cayley2` + single-launch fused Q+K pair), strictly symmetric 3-seed $360^\circ$ panoramas (`+3.36 / +3.10 dB` over FLA `GDN`, two-sided duality reversal, plus Seed-0 `Mamba-2`/pre-norm controls), and live H100 `CUDAGraph` `T=1` stateful decode against `16:4` GQA `Standard RoPE` (`4.56×` faster / `127×` smaller state at `B=32, T=64k`; `18.16×` / `508×` vs. MHA). Supersedes standalone provenance archive [`gauge-rope`](https://github.com/metanoetes/gauge-rope) (`v1.6.2`).

**Helical State-Gated Rotary Position Embeddings (`v2_spiral_62_2` & `v2_spiral_dekker_60_4`)**: coupling a causal EMA cosine-novelty Layer-0 semantic clock (plus deep split-depth role-split vault/ruler clocks), super-additive Value rotation, and 14-bit Dekker double-`bf16` helical far-mass control—retaining `O(log T)` / two-level TensorCore parallel chunk scan pretraining, `O(1)` (`33`-float/head EMA; `1`-float/head deep linear) immutable KV-cache inference state, and execution through an **unmodified Hopper cuDNN FlashAttention-3 attention kernel (`d_head ∈ {64, 128}`, `is_causal=True`)** wrapped by custom Triton pre-/post-attention clock, rotary, and Dekker ops (`0.887×` at `124M T=1024`—missing the `≥0.90×` prereg Gate B4 target—`0.909×` for `split_ema2_rolesplit_60_4`, `0.896×–0.901×` at `T=4096`, rising to `0.939×–0.980×` on untrained `1.2B` GQA weights).

> **Component Attribution, `v0.6.6`–`v0.6.7` Causal Closures, Concurrent 2026 Positioning, & Artifact Provenance:** Controlled ablations evaluate an asymmetric four-cell `124M` `(Static/Adaptive × Q/K vs. +V)` grid (single-seed on static and Q/K-only cells, distinct donor schedules) and separate *surviving* `16k`, *accessing* distant context, and *benefiting overall*: (1) **Fixed uniform helical damping** (`fixed_spiral_62_2`, $g_t \equiv 1$) flattens `16×` LM perplexity (`3.500` vs. `6.421` RoPE) yet is blind past `1k` (`+0.002` nats distant bigrams; `6.2%` untouched recall; `97%` of its `-0.064` `2k−16k` gap is single-`bf16` drift); (2) **Static per-head heterogeneous clocks**—both `+V` (`B2`, `87.1%` of Adaptive `+V`'s `0.0365`-nat `5M` FW gain, val-calibrated) and train-calibrated **Q/K-only** (`C2`, `495.7k tok/s`, `73.9%` of Adaptive Q/K's `0.0306`-nat gain)—collapse to **`16.4% / 14.8%`** untouched `16k` recall, lose to `2k` truncation on distant bigrams, and score **`+0.0057 / +0.0021–+0.0024`** on zero-adaptation `16k` counterfactual distant facts (`34.4%` side / `4.7%` [`6/128`] both-way calibrated); (3) **Dynamic content-gated role-split Q/K clocks** (`B3-min`) uniquely sustain `87.5%–93.0%` streaming `16k` recall, `+0.179` nats distant-bigram gain (`+0.078` over `2k`), and **`+0.181`** full-`16k`-clean counterfactual log-odds ($p=1.4\times 10^{-6}$ document-clustered): subtracting an independent neutral-prompt baseline converts raw near-chance `16k` decisions (`54.3%` side, `8.6%` [`11/128`] both-way) to **`79.7%` side (`204/256`) and `63.3%` both-way (`81/128`; untouched prose `74.2%` side, `51.6%` [`66/128`] both-way)** vs. `34.4%` side / `4.7%` (`6/128`) Static Q/K ($p=5.3\times 10^{-23}$) and `40.2%` side / `10.9%` (`14/128`) FoX (`D1b` two-entity swaps bound this `124M` effect to lexical presence; `D1c`'s earlier `2.76–3.16e-4` `fp32` residual was traced to post-`cumsum` subtraction of `C_{14335} ≈ 6k–12k` at 1 `fp32` ULP — computing the local `cumsum` independently in [`results/v0610_d1c_independent_cumsum.json`](results/v0610_d1c_independent_cumsum.json) yields **exact `0.0`** max diff across all 64 docs and all 50,304 vocab logits for the severed control and `2.43e-5` max / `6.21e-6` mean for the EMA-continuous rebased control), while frozen-Q/K perturbations (`C1a`) prove trained ID reliance (`+1.629` nats) and monotonic retrieval loss under distant Value phase noise (`+0.108 → -0.026`); and (4) **Direct `12×12` attention-mass audits (`D2a/D2b`) & 1-shot FA3 virtual sink + consult gate (`C3`, Qiu et al. 2025)** show all-target NLL improves through `4k` (`3.464 → 3.3490`) before trailing `2k` by `-0.061` (`Mask2k -0.045`): `vault_mscale` cuts designated vault (`h=0–2`) net interference **`7.3×`** (`-0.0436 → -0.0060`), exposing unfloored deep linear heads (`h=3–6`, `L2–L11`) carrying **`80.5%`** of remaining fixed-`16k` interference, while `C3` improves equal-token short-context LM (`3.441` FW, `57.80` WT-103, `125.9` LAMBADA; `1,544 s` wall time = `+28.0%` vs. `1,206 s` Role Q/K and `+30.8%` vs. `1,180 s` reload-logged extended RoPE, equal-token only; FoX leads `16k Q4` at `3.417` and Static `+V` leads Python PPL at `24.44`) yet places only **`0.016%`** vault mass on its sink at `16k`. Complete provenance is indexed in [`MANIFEST.md`](results/cross_repo_provenance/MANIFEST.md), [`MANIFEST_V063_ADDENDUM.md`](results/cross_repo_provenance/MANIFEST_V063_ADDENDUM.md), [`MANIFEST_V064_ADDENDUM.md`](results/cross_repo_provenance/MANIFEST_V064_ADDENDUM.md), [`MANIFEST_V066_ADDENDUM.md`](results/cross_repo_provenance/MANIFEST_V066_ADDENDUM.md), and [`MANIFEST_V067_ADDENDUM.md`](results/cross_repo_provenance/MANIFEST_V067_ADDENDUM.md), with Chinchilla scaling controls in [`SCALING_PLAN_ADDENDUM_V066.md`](SCALING_PLAN_ADDENDUM_V066.md) and [`SCALING_PLAN_ADDENDUM_V067.md`](SCALING_PLAN_ADDENDUM_V067.md).

![Architecture & Proposition-2 Role-Split Overview](paper/figures/fig0_architecture_schematic.svg)

---

## Core Mechanism

1. **Causal EMA Cosine-Novelty Semantic Clock (`O(log T)` parallel scan):**
   Each attention head projects pre-norm inputs to unit vectors $u_{t,h} \in \mathbb{R}^{d_g}$ and tracks a causal exponential moving average:
   $$S_{t,h} = \gamma_h S_{t-1,h} + (1 - \gamma_h) u_{t,h}, \qquad g_{t,h} = \tanh\!\big(\kappa_h (1 - \cos(u_{t,h}, S_{t-1,h}))\big) \in [0, 1)$$
   Accumulated semantic ticks $C_{m,h} = \sum_{t \le m} g_{t,h}$ pause on redundant echoes and advance on novel state transitions.

2. **FlashAttention-Compatible Value Rotation (`Q/K+V`):**
   Extending relative phase rotation $R(\Phi_m - \Phi_n)$ ($\Phi_{m,h,j} = C_{m,h}\theta_j$) to Values stamps retrieved vectors with relative semantic phase so $180^\circ$ out-of-phase overwritten states cancel around unmodified SDPA kernels:
   $$o_m = R(+\Phi_m) \sum_{n \le m} \alpha_{m,n} R(-\Phi_n) v_n$$

3. **Helical / Spiral Anti-Aliasing Inside Unmodified FlashAttention (`v2_spiral_qkv`):**
   Pure circular rotation wraps around $2\pi$ beyond `3×` novel horizons, while pure scalar forgetting (FoX) cannot target interior semantic offsets (`7.2%` vs. `99.2%`). Appending 2 non-rotary clock coordinates to `Q` (`[-λ_h C_m s, s]`) and `K` (`[s, λ_h C_n s]`, aligned to TensorCore multiples of 16) injects exact $-\lambda_h(C_m - C_n)$ helical damping inside unmodified `is_causal=True` FlashAttention with `attn_mask=None`.

---

## 1. 12-Layer / 124M `FineWeb-Edu` H100 Benchmark (`28` Runs, `14.1B` Tokens Total, `~4 tok/param`)

Full pre-registration, manuscript, compiled PDF, scaling plan, and results: [`PAPER.md`](PAPER.md) · [`paper/state_gated_rope.pdf`](paper/state_gated_rope.pdf) · [`paper/main.tex`](paper/main.tex) · [`PREREG_124M_BPE.md`](PREREG_124M_BPE.md) · [`SCALING_PLAN_350M_1P3B.md`](SCALING_PLAN_350M_1P3B.md) · [`SUMMARY_124M_BPE.md`](SUMMARY_124M_BPE.md) · [`results/reviewer2_v04_closure_124m.md`](results/reviewer2_v04_closure_124m.md) · [`results/rolesplit_closure_124m.md`](results/rolesplit_closure_124m.md) · [`results/decisive_closure_124m.md`](results/decisive_closure_124m.md) · [`results/audit_closure_124m.md`](results/audit_closure_124m.md) · [`results/reviewer2_closure_124m.md`](results/reviewer2_closure_124m.md) · [`GRANT_SUBMISSION_READY.md`](GRANT_SUBMISSION_READY.md) · [`LICENSE`](LICENSE).

![124M FineWeb-Edu Pretraining Loss & Held-Out Perplexity](paper/figures/fig1_fineweb_124m_loss.svg)

![Unprobed Zero-Shot Per-Position Cross-Entropy L(t) Across t = 1..4096](paper/figures/fig4_per_position_loss_4096.svg)

![Length-Generalizing Real-Prose Long-Context KV-Overwrite & Untouched Retention](paper/figures/fig2_long_context_kv_4096.svg)

![Unsupervised 12-Layer Linguistic Clock Hierarchy & Boundary Lift](paper/figures/fig3_clock_hierarchy_12layer.svg)

All arms share an identical 12-layer GPT-2 BPE backbone (`V = 50,304`, `d_model = 768`, `n_heads = 12`, `d_head = 64`, `T_train = 1024`, `bf16`, `torch.compile`), strictly parameter-matched via `d_ff` adjustment (`< 0.00035%` spread across the 5-arm factorial table below; `0.0151%` spread across all 12 audited architectures, `123.57M–123.59M` params) and trained for **`7,630` steps (`500M` `FineWeb-Edu` tokens/run)** on NVIDIA H100s:

| Metric (`123.59M` matched params, `500M` tok/run) | `standard_rope` (`3` seeds) | `unary_gated_qk` (`s0`) | `flash_scalar_forget` (`s0`) | `v2_spiral_qkv` (`s0`, `D_aug=80`) | **`v2_spiral_62_2` (`3` seeds, `d_head=64`)** |
|---|---:|---:|---:|---:|---:|
| **Held-Out `FineWeb-Edu` Val Loss (nats)** | `3.4861 ± 0.0034` | `3.4847` | `3.5000` | **`3.4494`** | **`3.4530 ± 0.0016` (`Δ = -0.0332`)** |
| **Held-Out `FineWeb-Edu` Val Perplexity** | `32.66 ± 0.11` | `32.61` | `33.12` | **`31.48`** | **`31.59 ± 0.05` (`-3.27%`)** |
| **Unprobed `L(t)` `1..1k` → `3k..4k` (`4×` OOD Stream, nats ↓)** | `3.4932 → 5.9661` (`PPL 390.0`) | — | — | — | **`3.4656 → 3.4334` (`PPL 31.0`, `12.6×`↓)** |
| **Unprobed `L(t)` `1..1k` → `3k..4k` (`4×` Contiguous Single-Doc ↓)** | `3.4924 → 5.6354` (`PPL 280.2`) | — | — | — | **`3.4601 → 3.4656` (`PPL 32.0`, `8.8×`↓)** |
| **KV-Overwrite `T=1024` (`1×` ID)** Prose Over / Untouch | **`0.992` / `0.966`** | `0.984 / 0.961` | `0.938 / 0.996` | `0.992 / 0.984` | `0.970 /` **`0.995`** |
| **KV-Overwrite `T=2048` (`2×` OOD)** Prose Over / Untouch | `0.247 / 0.466` | `0.781 / 0.660` | `0.633 / 0.734` | **`0.949 / 0.984`** | **`0.915 / 0.982`** |
| **KV-Overwrite `T=2048` (`2×` OOD)** Boilerplate Over / Untouch | `0.263 / 0.392` | `0.852 / 0.566` | `0.648 / 0.727` | **`0.961 / 0.988`** | **`0.927 / 0.993`** |
| **KV-Overwrite `T=4096` (`4×` OOD)** Prose Over / Untouch | `0.137 / 0.191` | `0.469 / 0.406` | `0.559 / 0.227` | `0.812 /` **`0.953`** | **`0.853` / `0.897`** |
| **KV-Overwrite `T=4096` (`4×` OOD)** Boilerplate Over / Untouch | `0.109 / 0.199` | `0.469 / 0.184` | `0.543 / 0.172` | `0.785 /` **`0.945`** | **`0.867` / `0.944`** |
| **Prose Stale-Memory Error (`T=2048` / `T=4096`, lower is better)** | `0.632 / 0.453` | `0.148 / 0.363` | `0.297 / 0.250` | **`0.051`** `/ 0.176` | `0.082 /` **`0.139`** |
| **12-Layer Clock Hierarchy (`Gate B3`, peak boundary lift)** | — | `12/12` (`1.38×`) | `12/12` (`1.47×`) | `12/12` (`1.49×`) | **`36/36` layers (`1.53×–1.73×`)** |
| **Compiled H100 Throughput (`T=1024` / `T=4096`, `tok/s`)** | `496.9k / 401.0k` | `454.1k / —` | `415.7k / —` | `373.0k / 287.3k` | **`440.7k` (`0.89×`) / `359.1k` (`0.90×`)** |
| **Zero-Shot `WikiText-103` Test PPL / `LAMBADA` Target PPL (`s0`, ↓)** | `62.04` / `164.55` | — | — | — | **`58.73` (`-0.055` nats) / `137.98` (`-16.1%`)** |
| **Unprobed `T=16,384` (`16×` OOD) `Q4` Stream / `n=64` Single-Doc NLL (`s0`, ↓)** | `6.671 / 6.421` (`St-YaRN: 3.568 / 3.743`) | — | — | — | **`3.391` (`PPL 29.7`) / `3.474` (zero rescaling)** |

> **Unified `124M` Text (`28` Runs, `14.1B` Tok), `127M` Prose+Code GQA (`4` Runs, `2.0B` Tok), `124.8M` Speech (`9` Runs, `4.5B` Tok) — `20.6B` Total LM Tokens:**
> - **`124M` Text Closure ([`results/decisive_closure_124m.md`](results/decisive_closure_124m.md), [`results/rolesplit_closure_124m.md`](results/rolesplit_closure_124m.md), [`results/reviewer2_v04_closure_124m.md`](results/reviewer2_v04_closure_124m.md), [`results/fineweb_124m_wallclock_rope.json`](results/fineweb_124m_wallclock_rope.json); `24` baseline/closure runs `12.08B` tok, expanded to `28` runs / `14.08B` tok in `v0.6.4–v0.6.6`):** Across all `5.00M` disjoint `FineWeb-Edu` tokens, all eight data-dependent Helical State-Gated RoPE variants (`3.4503–3.4577`) beat `standard_rope` (`3.4868`), global-RoPE `3:1` RoPE:NoPE **`irope_3to1`** (`3.4928`), authentic unclamped 14-bit Dekker `FoX` (`3.4746`), and constant-clock `fixed_spiral_62_2` (`3.4723`). Against an explicit **`+15.3%` extended-token wall-clock-matched `standard_rope` control (`576.7M` tok, `1,180s`, `3.4552` `5M` FW, `60.10` `WT-103`, `153.2` `LAMBADA`, `6.536` `16k` `Q4`, `9.4%/6.2%` `16k` prose recall)**, `v2_spiral_62_2` (`3.4561`) ties on raw `5M` ID NLL while **`split_ema2_rolesplit_60_4` (`500M` tok, `1,195s`) still leads (`3.4503` `s0` / `3.4527` `3s`)**, and both beat wall-clock RoPE decisively on `WT-103`, `LAMBADA`, `16k` `Q4`, and `16k` recall. Across **3 seeds (`s0, s1, s2`; raw JSONs in `results/rolesplit_closure_124m.json` + `results/reviewer2_v04_closure_124m.json["train_jobs"][1..2]`)**, role-split **`split_ema2_rolesplit_60_4`** (`451.7k tok/s` mean, `5.2×` smaller recurrent state) beats `standard_rope` on `3/3` seeds (`3.4469 ± 0.0017` vs. `3.4861 ± 0.0034` on `1.31M`, paired `t = -27.64, p = 0.0013, n = 3, df = 2`; full `5M` `3.4527 ± 0.0022`; `WT-103 59.11`; `LAMBADA 142.6`). Across **`n = 64` strictly disjoint `16k+` single documents**, all helical arms hold `Q4 = 3.4425–3.5715 ± 0.051` (`3.4875` 3s `+vm`), beating `standard_rope` (`6.421`), `irope_3to1` (`6.326`), `Dynamic-YaRN` (`4.854`), oracle `Static YaRN` (`3.743`), and oracle `irope_3to1 + Static YaRN` (`3.649`), while leading append-only streaming `16k` frozen-clock recall (`56%–78%` untouched prose vs. `7.0%` FoX, `6.2%` `fixed_spiral`, `10.2%` RoPE, `10.9%` `irope_3to1`; non-streaming oracle Static YaRN leads simple recall when $T$ is known upfront at higher LM loss).
> - **`127M` `8:4` GQA `85%` Prose + `15%` Python Pre-Flight (`1.5B` pilot tokens + `0.5B` Jacobian = `2.0B` total, `d_head = 128`, `seed = 0`; recovered raw JSON & checkpoint SHA-256 hashes archived in [`results/gqa127m_v22_preflight_recovered.json`](results/gqa127m_v22_preflight_recovered.json)):** Locked Stage-1 **`split_ema2_linear_gqa`** (`478k tok/s`) resolves prose-only Python variance and beats `standard_gqa_rope` across every audited LM metric simultaneously: combined `85/15` NLL `3.3729` vs. `3.4087` (`-0.036`), `5M` FW `3.6566` vs. `3.6940`, Python All `1.7655` vs. `1.7923`, `>=12`-space indent `3.151` vs. `3.251`, `WT-103` `74.28` vs. `78.20`, `LAMBADA` `14.90% / 238.9` vs. `14.15% / 283.1`, and `n=64` `16k` doc `Q4` `3.590` (`+vm`) vs. `6.091` (pure-NoPE vault `split_ema2_hybrid_vault_gqa` reaches `3.3668`, `73.80` `WT-103`, `15.56%` `LAMBADA`, and `3.570` `16k` `Q4`, trading `+0.079` nats on `>=12`-indent).
> - **`v0.6.4` `124M` Causal Closure ([`results/v064_prefix_utilization_16k.json`](results/v064_prefix_utilization_16k.json), [`results/v064_dekker_2ch_vs_4ch_h100.json`](results/v064_dekker_2ch_vs_4ch_h100.json), [`results/v064_b2_static_hetero_124m.json`](results/v064_b2_static_hetero_124m.json), [`results/v064_b3min_rolesplit_qk_124m.json`](results/v064_b3min_rolesplit_qk_124m.json); `+2` runs, bringing total `124M` runs to `26` before `v0.6.6`'s `C2/C3` brought it to `28` / `14.1B` tok):** Zero-adaptation `16k` distant-prefix testing (`n = 64` docs, identical `1k` local context) separates constant-clock `fixed_spiral_62_2` (`+0.002` nats on distant bigrams, blind past `1k`), `static_hetero_dekker_60_4` (`+0.068/+0.083`, `16.4%` untouched recall despite `3.455` `5M` FW / `24.44` Python PPL at `478k tok/s`), `split_ema2_rolesplit_60_4` (`+0.114` bigram `3s`, `84.6%/56.2%` `16k` prose), and **`split_ema2_rolesplit_qk_60_4` (V-rot OFF: `+0.163/+0.179` distant bigram beating `2k` truncation by `+0.078` nats zero-shot, `136.6` LAMBADA, `3.451` `16k` `Q4`, and `90.6%/87.5%` prose / `93.0%/90.6%` boilerplate task-adapted `16k` recall)**.
> - **8-Arm `124.8M` `kyutai/mimi` Speech Codec Study (`4.0B` fresh tokens, `12.5 Hz` RVQ-0, `seed = 0`; raw JSONs mirrored in [`results/cross_repo_provenance/`](results/cross_repo_provenance/MANIFEST.md); `PAPER.md §3.4`):** Audio-calibrated **`split_ema2_linear_audio`** sweeps `#1` ID MLS Test (`3.737` vs. `3.774` RoPE, `3.779` causal `CD-RoPE`, `3.755` FoX), `#1` `16k` (`22-min`) extrapolation (`3.765` vs. `4.195` RoPE / `4.208` `CD-RoPE`), and `#1` absolute NLL across `5/5` OOD `VoiceBank-DEMAND` regimes (`4.265` noisy pause vs. `4.356` FoX, while FoX has a slightly smaller clean→noisy delta `+0.491` vs. `+0.527`) with **`90.6%` per-frame suppression on inserted noisy pause frames** (`0.094` ticks/frame across `+2,248` frames, offset by `-196.8` fewer noisy-speech ticks for a `1.009×` net vault clock = `98.0%` aggregate growth attenuation vs. `4.604×` FoX blowup) at `90.1%` RoPE speed, and locking `hk = 0` to strictly unrotated pure NoPE (**Arm 8**) recovers `20×–23×` `T = 8k` speaker resumption (`+0.0020` raw, `77%` win / `+0.0023` `+vm`, `71%` win).
> - **`v0.6.0` Retrofit Boundary (`PAPER.md Appendix D`, raw JSONs in [`results/cross_repo_provenance/`](results/cross_repo_provenance/MANIFEST.md)) & Opt-In 1D Change-of-Variables Jacobian Measure (`+1.0B` tokens; [`PREREG_V06_JACOBIAN_1D.md`](PREREG_V06_JACOBIAN_1D.md), [`results/v06_jacobian_1d.md`](results/v06_jacobian_1d.md), [`results/v06_jacobian_1d_diag.md`](results/v06_jacobian_1d_diag.md)):** Per-KV-group `σ_logit` 2-plane Dekker carving (supported natively via 2D `inv_freq` in `gqa_v21.py` / `jax_gqa_v21.py` and [`examples/hf_gqa_retrofit.py`](examples/hf_gqa_retrofit.py)) cuts step-0 retrofit shock `1,074×` vs. DroPE on `OLMo-2-0425-1B` (`+0.0034` nats; `194×` 3-split mean-abs vs. full DroPE / `294×` text-split vs. blind `T[:-2]` on `Qwen3-VL-4B`), while `25M`-token surgery proves adaptive clocks require from-scratch pretraining due to dense-prose RoPE Lock-In. Embedding the zero-parameter 1D change-of-variables Jacobian key measure (`+β·log(g_n + 1e-4)`, opt-in `enable_jacobian=True`) **passes Gate `J1`** on both `127M` Text+Code (`3.3702` combined, `1.759` Python, `16.51%` LAMBADA in checkpoint-reloaded `gqa127m_v22_preflight_recovered.json`, superseding training-end `bf16` eval `1.7654 / 14.88% / 16.53%` in the frozen `v0.6.0` archive `v06_jacobian_1d_diag.md`; paired `16k` re-probe `+12.5/+30.5 pp` untouched vs. `-10.2/-7.8 pp` overwritten trade-off) and `124.8M` Speech Arm 9 (`3.7635` `#1` `16k`, `3.861` `#1` noisy onset, `0.975×` vault clock), while **pre-registered absolute-threshold (`τ = 0.05`) physical KV-eviction Gates `J2` & `J3` FAILED** (reported candidly in `Appendix E`; a post-hoc scale-invariant relative-threshold diagnostic `g < τ_rel·ḡ_k` yields `3.08×–3.35×` fixed-`τ_rel` / `1.50×` matched-budget shift drop on `VB noisy+2s` while dense BPE prose remains better served by Sink+Window).

![Cross-Modality 8-Arm 124.8M kyutai/mimi Speech Codec Validation](paper/figures/fig5_cross_modality_audio_124m.svg)

---

## 2. 81-Model Synthetic Benchmark Summary (`9 Arms × 3 Benchmarks × 3 Seeds`)

Full pre-registrations and results: [`PREREG.md`](PREREG.md) · [`PREREG_v2.md`](PREREG_v2.md) · [`SUMMARY.md`](SUMMARY.md) · [`SUMMARY_v2.md`](SUMMARY_v2.md) · [`results/all_9arms_tables.md`](results/all_9arms_tables.md).

| Condition (`mean ± std`, `ddof=1`, 3 seeds, `~82.9k` matched params) | `standard_rope` | `unary_gated_qk` | `scalar_forget` (FoX) | `state_gated_qkv` (`v1`) | **`v2_spiral_qkv`** |
|---|---:|---:|---:|---:|---:|
| **MQAR** OOD `rep_L256` | `0.179 ± 0.034` | `0.452 ± 0.227` | `0.861 ± 0.002` | `0.879 ± 0.068` | **`0.933 ± 0.009`** |
| **MQAR** OOD `rep_L384` (`6.1× T_train`) | `0.061 ± 0.028` | `0.255 ± 0.206` | `0.824 ± 0.013` | `0.784 ± 0.173` | **`0.915 ± 0.003`** |
| **MQAR** OOD `motif2_L256` (`A B A B`) | `0.183 ± 0.030` | `0.538 ± 0.205` | `0.931 ± 0.004` | `0.417 ± 0.104` | **`0.941 ± 0.004`** |
| **MQAR** OOD `nonrep_L256` (`4×` novel) | `0.210 ± 0.026` | `0.752 ± 0.165` | `0.949 ± 0.004` | `0.262 ± 0.177` | **`0.958 ± 0.003`** |
| **KV-Overwrite** ID `rep` Acc (Stale Err) | `0.905` (`0.055`) | `0.909` (`0.053`) | `0.821` (`0.117`) | `0.927` (`0.027`) | **`0.931`** (**`0.032`**) |
| **KV-Overwrite** OOD `rep_L256` Overwrite / Untouched | `0.177 / 0.018` | `0.494 / 0.439` | `0.693 / 0.787` | `0.579 / 0.748` | **`0.816 / 0.841`** |
| **KV-Overwrite** OOD `U=24 nonrep` Overwrite (Stale Err) | `0.758` (`0.127`) | `0.841` (`0.098`) | `0.858` (`0.085`) | `0.571` (`0.345`) | **`0.865`** (**`0.084`**) |
| **Semantic-Offset** OOD `dwell12` (`k ∈ {4,6,8}`) | `0.019 ± 0.004` | `0.020 ± 0.005` | `0.072 ± 0.010` | **`0.994 ± 0.004`** | **`0.992 ± 0.003`** |

---

## 3. `v2.1` Drop-In `1.3B–70B` Grouped-Query Attention (`d_head = 128`) Module ([`state_gated_rope/gqa_v21.py`](state_gated_rope/gqa_v21.py), [`results/gqa_v21_1p3b_h100_bench.md`](results/gqa_v21_1p3b_h100_bench.md))

350M & 1.2B Chinchilla scaling pre-registration, v0.6.2 baseline addendum, multi-GPU DDP + `64k` RULER runner, prepared CPU/`interpret=True`-verified JAX/TPU Pallas `SplashAttention` harness (`train_jax_tpu_scale.py`, no TPU runs logged yet), and pretrained GQA retrofit helper: [`SCALING_PLAN_350M_1P3B.md`](SCALING_PLAN_350M_1P3B.md) · [`SCALING_PLAN_ADDENDUM_V062.md`](SCALING_PLAN_ADDENDUM_V062.md) · [`train_gqa_scale.py`](train_gqa_scale.py) · [`train_jax_tpu_scale.py`](train_jax_tpu_scale.py) · [`state_gated_rope/jax_gqa_v21.py`](state_gated_rope/jax_gqa_v21.py) · [`examples/hf_gqa_retrofit.py`](examples/hf_gqa_retrofit.py).

`HelicalStateGatedGQA` packages all five scaling upgrades for Llama-3 / Qwen-2.5 GQA architectures (`d_head = 128`, `H_q : H_kv` KV-group clock sharing, single fused `W_qkvu` GEMM with `0` dead weights, **role-split per-group floor** with hard-zero $\epsilon_0 \equiv 0$ on long-horizon retrieval group `0` + uncapped $\epsilon_{H_{\text{kv}}-1} \in (0, 1)$ initialized to `0.85` on the syntactic ruler group, optional **`split_ema2_linear_gqa`** mode cutting 24-layer recurrent KV state `9.0×` to `352` floats plus **`fox_dekker_gqa`** control, `124 + 4 = 128` 14-bit Dekker double-`bf16` helical split with `_apply`-preserved `fp32` `inv_freq`, and a single-kernel `@triton.jit` `T = 1` KV-cache decode op):

```python
import torch
from state_gated_rope import HelicalStateGatedGQA

attn = HelicalStateGatedGQA(d_model=2048, n_heads=16, n_kv_heads=4, d_gate=32).cuda().bfloat16()
x = torch.randn(2, 4096, 2048, device="cuda", dtype=torch.bfloat16)
out, _ = attn(x)  # Unmodified Hopper cuDNN 9 FlashAttention-3 (enable_gqa=True)
```

| `1.2B` GQA (`24L, d=2048, GQA 16:4, d_head=128`, `1,166.38M` matched params) on H100 | `standard_gqa_rope` (`d_ff=5504`) | **`helical_gqa_v21` (`d_ff=5488`, `99.71%` MLP kept)** | Parity / Precision |
|---|---:|---:|---:|
| **Compiled `bf16` Training `T = 1,024` / `4,096` / `16,384` (`tok/s`)** | `73.2k / 63.3k / 43.5k` | **`68.7k / 60.2k / 42.7k`** | **`0.939× / 0.951× / 0.980×`** |
| **Captured `CUDAGraph` `T = 1` Decode `B = 1` / `B = 32` (`KV = 4,096`, `tok/s`)** | `490.4` (`2.04 ms`) / `7,229.1` | **`474.6` (`2.11 ms`) / `7,090.1`** | **`0.968× / 0.981×`** |
| **Live `T = 65,536` (`64k`) `bf16` Decay Logit Error (`126+2` single vs. `124+4` Dekker)** | `9.2015` nats (single-`bf16` cliff) | **`0.0191` nats** (`111.6 ms`, `1.81 GB` VRAM) | **`481×` sharper** |

---

## Quickstart

### 1. Run Unit Tests & Synthetic Benchmarks
```bash
pytest -q
python3 modal_fineweb_124m.py --local-smoke
python3 run_benchmarks.py --arms standard_rope scalar_forget state_gated_qkv v2_spiral_qkv --seeds 0 1 2
```

### 2. Run 12-Layer / 124M `FineWeb-Edu` Benchmark on Modal H100s ([`PREREG_124M_BPE.md`](PREREG_124M_BPE.md))
```bash
# Quick H100 verification smoke test (~$0.15, ~2 min)
modal run modal_fineweb_124m.py --mode smoke --arms standard_rope,v2_spiral_qkv

# Full 4-arm 500M-token/arm (2.0B total) 124M FineWeb-Edu sweep across parallel H100s (~$6.40)
modal run modal_fineweb_124m.py --mode confirmatory_500m --max-dollars 20.0
```
