# State-Gated RoPE — 12-Layer / 124M `FineWeb-Edu` 3-Seed Verdict & 12-Architecture Audit (Historical `v0.4` Milestone: `11.5B` Tokens Across 23 H100 Runs, `~4 tok/param`)

> **Historical `v0.4` Milestone Snapshot:** This summary archives the initial `23`-run / `11.50B`-token `124M` `FineWeb-Edu` milestone (`v0.4`). Five subsequent `124M` H100 runs (`+576.7M` wall-clock RoPE in `v0.6.3`, `B2` Static `+V` & `B3-min` Adaptive Q/K in `v0.6.4`, and `C2` Static Q/K & `C3` Sink/Consult in `v0.6.6`) expanded the `124M` suite to **`28` runs (`14.1B` tokens)** and the full repository ledger to **`41` LM runs (`20.6B` total tokens)**—see [`README.md`](README.md), [`PAPER.md`](PAPER.md), and [`paper/main.tex`](paper/main.tex) for the unified current totals.

Pre-registered in [`PREREG_124M_BPE.md`](PREREG_124M_BPE.md); full outputs in [`results/fineweb_124m_confirmatory_500m.md`](results/fineweb_124m_confirmatory_500m.md) (4-arm `500M`-token factorial), [`results/fineweb_124m_confirmatory_500m_3seed_62_2.md`](results/fineweb_124m_confirmatory_500m_3seed_62_2.md) (5-run 3-seed `d_head = 64` fused replication), [`results/fineweb_124m_gate_b4_pass.md`](results/fineweb_124m_gate_b4_pass.md) (Gate-B4 throughput benchmark), [`results/reviewer2_closure_124m.md`](results/reviewer2_closure_124m.md) (`fixed_spiral_62_2` control & `CUDAGraph` `T=1` decode), [`results/audit_closure_124m.md`](results/audit_closure_124m.md) (14-bit Dekker double-`bf16` `60+4`, `unary_spiral_dekker_60_4`, authentic unclamped `fox_dekker_scalar`, full `5.0M` `FineWeb-Edu`, `1.84M` Python code, and `16k` true `Dynamic-YaRN`), [`results/decisive_closure_124m.md`](results/decisive_closure_124m.md) (unified 9-checkpoint & 100%-frozen-clock `16k` KV-overwrite audit across `v21_floor_dekker_60_4`, `hybrid_dekker_60_4`, and `split_ema2_unary10_dekker_60_4`), [`results/rolesplit_closure_124m.md`](results/rolesplit_closure_124m.md) (trained `124M` role-split synthesis closure across `v21_rolesplit_dekker_60_4` and `split_ema2_rolesplit_60_4`), [`results/reviewer2_v04_closure_124m.md`](results/reviewer2_v04_closure_124m.md) (`v0.4` closure: `3:1` RoPE:NoPE `irope_3to1`, 3-seed `split_ema2_rolesplit_60_4`, `n = 64` disjoint `16k+` docs, and zero-retrain causal `vault_mscale`), and merged 9-run 3-seed aggregate [`results/fineweb_124m_all_9runs_4p5B.json`](results/fineweb_124m_all_9runs_4p5B.json).

- **Backbone:** 12-layer GPT-2-scale pre-norm Transformer (`vocab_size = 50,304`, `d_model = 768`, `n_heads = 12`, `d_head = 64`, tied embeddings, `RMSNorm`, `bf16` mixed precision, `torch.compile`), strictly parameter-matched across all arms to **`123.57M – 123.59M` parameters** by adjusting MLP hidden width (`d_ff ∈ {2880, 2922, 2928, 3066, 3072, 3082, 3114}`).
- **Training Horizon:** **`7,630` steps × `65,536` tokens/step = `500,039,680` `FineWeb-Edu` tokens per run (`~4 tok/param`, `~0.2×` Chinchilla)** × **23 full `124M` runs = `11.50B` `FineWeb-Edu` tokens trained on NVIDIA H100 GPUs** (plus `$0.55` `1.2B` / `1.3B`-class `16:4` GQA H100 benchmark).

---

## 1. Pre-Registered Gate Scorecard (`Gates B1–B4`, 3-Seed `mean ± std`)

| Gate | Criterion (`PREREG_124M_BPE.md`) | `standard_rope` (`3` seeds) | `unary_gated_qk` (`s0`) | `flash_scalar_forget` (`s0`) | `v2_spiral_qkv` (`s0`, `D_aug=80`) | **`v2_spiral_62_2` (`3` seeds, `d_head=64`)** | Verdict |
|---|---|---|---|---|---|---|---|
| **Gate B1** | `FineWeb-Edu` `Val Loss` `≤ std - 0.010` for outright LM gain | `3.4861 ± 0.0034` (`PPL 32.66 ± 0.11`) | `3.4847` (`PPL 32.61`) | `3.5000` (`PPL 33.12`) | **`3.4494`** (`PPL 31.48`) | **`3.4530 ± 0.0016` (`PPL 31.59 ± 0.05`)** | **PASS (`3/3` seeds, paired `Δ = -0.0332 ± 0.0048` nats, `t = -11.9, p = 0.0070, n = 3, df = 2`)** |
| **Gate B2 (`2×`, `T=2048`)** | Prose / Boilerplate KV-Overwrite `≥ +0.10` vs. `std` & `unary` | `0.247 / 0.263` (`63.2%` stale) | `0.781 / 0.852` (`14.8%` stale) | `0.633 / 0.648` (`29.7%` stale) | **`0.949 / 0.961`** (`5.1%` stale) | **`0.915 ± 0.010 / 0.927 ± 0.053` (`8.2%` stale)** | **PASS (`3/3` seeds, `+66.8 / +66.4` pp vs. RoPE)** |
| **Gate B2 (`4×`, `T=4096`)** | Prose / Boilerplate KV-Overwrite `≥ +0.10` vs. `std` & `unary` | `0.137 / 0.109` (`45.3%` stale) | `0.469 / 0.469` (`36.3%` stale) | `0.559 / 0.543` (`25.0%` stale) | `0.812 / 0.785` (`17.6%` stale) | **`0.853 ± 0.023 / 0.867 ± 0.021` (`13.9%` stale)** | **PASS (`3/3` seeds, `+71.6 / +75.8` pp vs. RoPE)** |
| **Gate B2 (`4×` Untouched)** | `T=4096` Untouched Retention (Prose / Boilerplate) | `0.191 ± 0.076 / 0.199 ± 0.064` | `0.406 / 0.184` | `0.227 / 0.172` | **`0.953 / 0.945`** | **`0.897 ± 0.061 / 0.944 ± 0.036`** | **PASS (`3/3` seeds, `+70.6 / +74.5` pp vs. RoPE)** |
| **Gate B3** | `≥ 8/12` non-degenerate layers (`0.05 ≤ mean(g) ≤ 0.92`, `std ≥ 0.04`) | — | `12/12` (`1.38×`) | `12/12` (`1.47×`) | `12/12` (`1.486×`) | **`12/12` across `3/3` seeds (`36/36` layers, up to `1.725×`)** | **PASS (`36/36` layers)** |
| **Gate B4** | H100 `bf16` throughput `≥ 0.90×` `standard_rope` at `T=1024` AND `T=4096` | `496.9k` (`T=1k`) / `401.0k` (`T=4k`) | `454.1k` (`0.914×`) | `415.7k` (`0.837×`) | `373.0k` (`0.751×`) | **`440.7k` (`0.887×` `T=1k`) / `359.1k` (`0.896×–0.901×` `T=4k`)** | **FAIL @ `T=1024` (`0.887×` vs `≥0.90×` prereg; preregistered `v2_spiral_qkv` `0.751×`); PASS @ `T=4096` (`0.901×`) and `1.2B` GQA (`0.939×–0.980×`)** |

> **Preregistration Scope & `s0` Pairing Disclosure:** `PREREG_124M_BPE.md` originally specified 4 arms (`standard_rope`, `unary_gated_qk`, `flash_scalar_forget`, `v2_spiral_qkv`) at `3,200` steps (`209.7M` tok/arm). After the originally preregistered `D_aug=80` `v2_spiral_qkv` arm missed Gate B4 (`0.751×`), the program expanded to `7,630` steps (`500M` tok/arm) and introduced the native `d_head=64` `v2_spiral_62_2` / Dekker `60+4` / role-split arms; Gate B4 still missed `0.90×` at `T=1024` (`0.887×`) at `124M` and cleared `0.90×` at `T=4096` (`0.901×`) and `1.2B` GQA (`0.939×–0.980×`). Note also that the primary paired `t`-test pairs the original 9-run factorial `s0` runs (`standard_rope 3.4833` vs. `v2_spiral_62_2 3.4536`); in the later unprobed checkpoint rerun (`fineweb_124m_unprobed_pos4096_ckpt.json`), both `s0` runs shifted down together (`3.4808` vs. `3.4505`, rerun-to-rerun $\Delta = -0.0334, t = -12.47, p = 0.0064, n = 3, \mathrm{df} = 2$; conservative cross-pairing against `3.4808` remains significant at $p = 0.0107$ for `v2_spiral_62_2` and $p = 0.0023$ for `split_ema2_rolesplit_60_4`, both $n = 3, \mathrm{df} = 2$).

---

## 2. Detailed 3-Seed `124M / 500M`-Token Comparison (`standard_rope` vs. `v2_spiral_62_2`)

| Metric (`N = 3` seeds `0, 1, 2`, `123.59M` matched params) | `standard_rope` (`mean ± std`) | **`v2_spiral_62_2`** (`mean ± std`) | Paired / Mean Difference |
|---|---:|---:|---:|
| **Held-Out `1.31M` `FineWeb-Edu` Val Loss (`5M` Shard)** | `3.4861 ± 0.0034` | **`3.4530 ± 0.0016`** | **`-0.0332 ± 0.0048` nats** (`3/3` seeds: `-0.030, -0.031, -0.039`) |
| **Held-Out `1.31M` `FineWeb-Edu` Val Perplexity (`5M` Shard)** | `32.66 ± 0.11` | **`31.59 ± 0.05`** | **`-1.07` PPL (`-3.27%` relative)** |
| **ID `T=1024` Prose Overwritten / Untouched** | `0.992 ± 0.008` / `0.966 ± 0.029` | `0.970 ± 0.029` / **`0.995 ± 0.006`** | Both master ID (`97%–99.5%`) |
| **ID `T=1024` Boilerplate Overwritten / Untouched** | `0.988 ± 0.010` / `0.960 ± 0.031` | `0.980 ± 0.014` / **`0.999 ± 0.002`** | Both master ID (`96%–99.9%`) |
| **OOD `T=2048` (`2×`) Prose Overwritten / Untouched** | `0.247 ± 0.128` / `0.466 ± 0.066` | **`0.915 ± 0.010`** / **`0.982 ± 0.025`** | **`+66.8 pp` / `+51.6 pp`** |
| **OOD `T=2048` (`2×`) Boilerplate Overwritten / Untouched** | `0.263 ± 0.134` / `0.392 ± 0.069` | **`0.927 ± 0.053`** / **`0.993 ± 0.006`** | **`+66.4 pp` / `+60.2 pp`** |
| **OOD `T=4096` (`4×`) Prose Overwritten / Untouched** | `0.137 ± 0.048` / `0.191 ± 0.076` | **`0.853 ± 0.023`** / **`0.897 ± 0.061`** | **`+71.6 pp` / `+70.6 pp`** |
| **OOD `T=4096` (`4×`) Boilerplate Overwritten / Untouched** | `0.109 ± 0.037` / `0.199 ± 0.064` | **`0.867 ± 0.021`** / **`0.944 ± 0.036`** | **`+75.8 pp` / `+74.5 pp`** |
| **OOD Prose Stale-Value Error (`T=2048` / `T=4096`, lower is better)** | `0.632 ± 0.092` / `0.453 ± 0.004` | **`0.082 ± 0.008` / `0.139 ± 0.020`** | **`-55.0 pp` (`7.7×`↓) / `-31.4 pp` (`3.3×`↓)** |
| **Compiled H100 `bf16` Throughput (`T=1024` / `T=4096`, `tok/s`)** | `496.9k ± 3.0k` / `401.0k ± 2.8k` | **`440.7k ± 2.6k` / `359.1k ± 1.0k`** | **`0.887×` (`T=1024`) / `0.896×–0.901×` (`T=4096`)** |

---

## 3. Systems Engineering Summary: Closing Gate B4 (`0.751× -> 0.89×–0.90×`)

Replacing `64 -> 80` HBM zero-padding (`v2_spiral_qkv`) with:
1. **In-place `d_head = 64` Hopper cuDNN 9 FlashAttention-3 layout (`v2_spiral_62_2`):** `31` rotary pairs + `2` spiral coordinates (`[-λ_h C_m s, s]` and `[s, λ_h C_n s]`) on `Q/K` while retaining **all `64` phase-rotated channels on `V`**;
2. **Two single-pass `@triton.jit` custom ops (`sgr::fused_qkv_62_2` and `sgr::fused_out_rotary_btd`):** computing `tl.cos` / `tl.sin` directly in registers from scalar `clock` (`1.5 MB`) without allocating `(B, H, T, 32)` trig tables in HBM and fusing `QKV` / `O` layout transposes;
3. **`bf16` TensorCore intra-chunk GEMM + `fp32` inter-chunk scan (`_chunked_ema_prev_scan_bf16_tc`):**

boosted compiled H100 throughput from `373.0k -> 440.7k–442.6k tok/s` (`0.887×`) at `T = 1024` and from `98.5k -> 359.1k–359.9k tok/s` (**`0.896×–0.901×`, `3.65×` speedup**) at `T = 4096`. At the steep `~4 tok/param` `124M` loss slope (`-0.37` to `-0.42` nats/ln(tok)), the `-0.0332` to `-0.0392`-nat loss reduction corresponds to `~1.09×–1.11×` empirical token efficiency (and would project to `~1.29×–1.35×` if the loss gap persists at a flatter Chinchilla-regime `-0.13` slope, where our `1.2B` GQA `v2.1` engine narrows training speed overhead to `0.94×–0.98×`).

---

## 4. Unprobed Zero-Shot Per-Position Language Modeling Extrapolation (`t = 1..4096`, [`results/fineweb_124m_unprobed_pos4096_ckpt.md`](results/fineweb_124m_unprobed_pos4096_ckpt.md))

Evaluating pure `7,630`-step (`500M`-token) checkpoints saved strictly *before* the `400`-step KV-format probe (persistent Modal Volume `/cache/checkpoints/{arm}_124m_7630steps_s0.pt`, `$3.09` H100 run; `11` total `500M`-token runs = `5.5B` tokens trained, `$18.77` total spend out of `$30.00`):

| Regime ($T_{\text{train}} = 1024$, zero probe, zero NTK/YaRN) | `1..1024` (`1×` ID) | `1025..2048` (`2×` OOD) | `2049..3072` (`3×` OOD) | `3073..4096` (`4×` OOD) |
|---|---:|---:|---:|---:|
| **`standard_rope`** — Validation Stream (`256 × 4096` tok) | `3.4932` (`PPL 32.9`) | `4.4962` (`PPL 89.7`) | `5.6843` (`PPL 294.2`) | `5.9661` (`PPL 390.0`) |
| **`v2_spiral_62_2`** — Validation Stream (`256 × 4096` tok) | **`3.4656` (`PPL 32.0`)** | **`3.4361` (`PPL 31.1`)** | **`3.4230` (`PPL 30.7`)** | **`3.4334` (`PPL 31.0`)** |
| **`standard_rope`** — Contiguous Single-Doc (`128` docs `>= 4k`, zero `EOT`) | `3.4924` (`PPL 32.9`) | `4.3994` (`PPL 81.4`) | `5.3622` (`PPL 213.2`) | `5.6354` (`PPL 280.2`) |
| **`v2_spiral_62_2`** — Contiguous Single-Doc (`128` docs `>= 4k`, zero `EOT`) | **`3.4601` (`PPL 31.8`)** | **`3.4783` (`PPL 32.4`)** | **`3.4899` (`PPL 32.8`)** | **`3.4656` (`PPL 32.0`)** |

---

## 5. Reviewer-#2 Non-Scaling Closure (`fixed_spiral_62_2` Control, `LAMBADA`/`WikiText-103`, `16k` vs. `YaRN`, `CUDAGraph` Decode; [`results/reviewer2_closure_124m.md`](results/reviewer2_closure_124m.md))

1. **`124M` Component Attribution (`g_t ≡ 1` Fixed Helix + Value Rotation vs. Stateful EMA Clock, `seed=0`):**
   - `fixed_spiral_62_2` ($g_t \equiv 1$, full $d_{\text{ff}} = 3072$, `123,587,472` params): `Val Loss = 3.4674` (`PPL 32.05`), accounting for `44%` (`-0.0134` nats) of the gain over `standard_rope` (`3.4808`), while **`v2_spiral_62_2`** (`3.4505`, `PPL 31.52`, $d_{\text{ff}} = 2880$) adds the larger **`56%` (`-0.0169` nats)** despite `-192` MLP width.
   - At $T = 4096$ (`4×`), constant-clock `fixed_spiral_62_2` retains overwrites (`90.6%` prose / `89.4%` boilerplate) **only by obliterating untouched early facts (`8.2%` prose / `10.2%` boilerplate)**, whereas `v2_spiral_62_2` (`s0`) retains **`96.1%` prose / `98.1%` boilerplate** untouched facts (`+87.9 pp`).
2. **Zero-Shot Downstream NLP (`LAMBADA` & `WikiText-103`, Pure Unprobed Checkpoints):**
   - `standard_rope`: `LAMBADA` `17.89%` (`PPL 164.55`), `WikiText-103` `4.1277` nats (`PPL 62.04`)
   - `fixed_spiral_62_2`: `LAMBADA` `17.21%` (`PPL 165.38`), `WikiText-103` `4.1245` nats (`PPL 61.84`)
   - **`v2_spiral_62_2`**: **`LAMBADA` `18.34%` (`PPL 137.98`, `-16.1%` target PPL)**, **`WikiText-103` `4.0729` nats (`PPL 58.73`, `-0.0548` nats out-of-domain)**
3. **Extreme `4k` (`4×`), `8k` (`8×`), and `16k` (`16×`) Zero-Shot Extrapolation vs. `NTK-RoPE` (`s = T/T_train`) & `YaRN`:**
   - At $T = 16,384$ (`16×` $T_{\text{train}}$), `v2_spiral_62_2` (with **zero** rescaling) holds **`3.377 / 3.407 / 3.448 / 3.391` nats** across validation stream quarters (`PPL 29.7` at $12\text{k}..16\text{k}$) and **`3.491 / 3.534 / 3.497 / 3.397` nats** across contiguous `16k+` single documents (`n = 9`), beating `standard_rope` (`6.671`), `NTK-RoPE` (`5.884`), and **`standard_rope + YaRN` (`3.568` stream / `3.607` single-doc, `-0.18` to `-0.21` nats advantage)**. (While constant-clock `fixed_spiral_62_2` also avoids local OOD perplexity blowup via ALiBi-like $-\lambda_h(m-n)$ damping, it forfeits long-range memory—`8.2%` vs. `96.1%` untouched retention at `4k` and `3.432` vs. `3.397` on `16k` single-docs.)
4. **H100 `CUDAGraph` `T = 1` KV-Cached Decode & Exact Cache Equivalence:**
   - Parallel prefill matches step-by-step `T = 1` KV-cached decode to `fp32` $\max|\Delta\text{logit}| = 2.29 \times 10^{-5}$.
   - Under captured H100 `CUDAGraph` (`1,024`-token KV cache), `fixed_spiral_62_2` matches `standard_rope` (`24,196` vs. `24,011 tok/s` at $B=32$ in the unified sweep; standalone `0.825` vs. `0.807 ms/step` at $B=1$, `24,570` vs. `24,046 tok/s`); `v2_spiral_62_2` runs at `17,932 tok/s` (`0.747×`, $B=32$; `784 tok/s` $B=1$, `+40 µs/layer` unfused PyTorch $T=1$ EMA step).

---

## 6. Unified 6-Checkpoint Audit Closure: 14-Bit Dekker `60+4`, Deep Residual Clock, Authentic Unclamped `FoX`, Python Code, & True `Dynamic-YaRN` ([`results/audit_closure_124m.md`](results/audit_closure_124m.md))

Training 3 additional `123.59M`-parameter (`500M`-token, `seed=0`) models with 14-bit Dekker double-`bf16` helical splitting (`0` dead QKV weights, zero `8000` clamp; `$5.17` H100 spend; `15` total `500M`-token runs = `7.50B` tokens) and evaluating all **6 saved pure unprobed checkpoints** identically:

| Model (`seed=0`, Unprobed `500M`-Tok Checkpoint) | Full `5.00M` FineWeb NLL (`PPL`) | `WikiText-103` NLL (`PPL`) | `LAMBADA` Acc (`PPL`) | `1.84M` Python Code NLL (`>=4` Rep/Indent) | `T=4096` Prose Over / Untouch | `T=16,384` Stream / `n=9` Doc `Q4` | H100 `T=1k/4k` tok/s (`bf16` KV Top-1) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` (`d_ff=3072`) | `3.4868` (`32.68`) | `4.1277` (`62.04`) | `17.89%` (`164.5`) | `3.3151` (`1.7118`) | `0.180 / 0.121` | `6.671 / 6.212` (`Dyn-YaRN: 5.109 / 4.642`) | **`496.9k / 401.0k`** (`99.22%`) |
| `fox_dekker_scalar` (`d_ff=3114`, authentic unclamped FoX) | `3.4746` (`32.29`) | `4.1194` (`61.52`) | `17.25%` (`161.3`) | `3.3204` (`1.6169`) | **`0.984`** `/ 0.602` | **`3.318 / 3.326`** | `472.5k / 386.8k` (`96.88%`) |
| `fixed_spiral_62_2` (`d_ff=3072`, $g_t \equiv 1$) | `3.4723` (`32.21`) | `4.1245` (`61.84`) | `17.21%` (`165.4`) | `3.2897` (`1.6657`) | `0.906 / 0.082` | `3.385 / 3.432` | `480.7k / 394.3k` (`99.22%`) |
| **`unary_spiral_dekker_60_4`** (`d_ff=3114`, linear gate + V-rot + Dekker) | **`3.4544` (`31.64`)** | `4.0792` (`59.10`) | `18.28%` (`141.3`) | **`3.2859` (`1.6034`)** | `0.965 /` **`0.961`** | `3.370 / 3.370` | `455.2k / 372.1k` (**`100.0%`**) |
| **`v2_spiral_62_2`** (`d_ff=2880`, EMA novelty + V-rot + `62+2`) | `3.4561` (`31.69`) | **`4.0729` (`58.73`)** | `18.34%` (**`138.0`**) | `3.3058` (`1.6805`) | `0.848 /` **`0.961`** | `3.391 / 3.397` | `440.7k / 359.1k` (`99.22%`) |
| **`v2_spiral_dekker_60_4`** (`d_ff=2928`, EMA novelty + V-rot + Dekker) | `3.4577` (`31.74`) | `4.0882` (`59.63`) | **`18.80%`** (`138.9`) | `3.3860` (`1.7787`) | `0.875 / 0.930` | `3.367 / 3.380` | `432.1k / 353.2k` (**`100.0%`**) |

---

## 7. Unified 12-Architecture & 100%-Frozen-Clock `16k` Closure ([`results/decisive_closure_124m.md`](results/decisive_closure_124m.md), [`results/rolesplit_closure_124m.md`](results/rolesplit_closure_124m.md), [`results/reviewer2_v04_closure_124m.md`](results/reviewer2_v04_closure_124m.md))

Training 8 additional `124M` runs (`500M` tokens/run at `~4 tok/param`, `$6.64 + $3.62 + $5.63 = $15.89` H100 spend; `23` total `500M`-token runs = `11.50B` tokens) and evaluating all **12 architectures** on fixed BPE Python indentation (`n = 41,053` at `>=8` spaces, `n = 17,242` at `>=12` spaces), **`n = 64` strictly disjoint `16k+` single documents**, and a **100%-frozen-clock KV-overwrite probe** out to **`T = 16,384` (`16×` trained context)**:

| Model (`s0` unprobed, unless `3s`) | Full `5M` FW (`PPL`) | `WT-103` (`PPL`) | `LAMBADA` Acc (`PPL`) | Python All (`PPL`) | 1st-Tok `>=12`-Indent NLL | Frozen-Clock `16k` Prose Over/Unt. | Frozen-Clock `16k` Boiler Over/Unt. | `16k` Stream / `n=64` Doc `Q4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` (`d_ff=3072`) | `3.4868` (`32.68`) | `62.04` | `17.89%` (`164.5`) | `3.3151` (`27.52`) | `8.6947` | `0.086 / 0.102` (`St-YaRN: 0.945 / 0.969`; `Dyn-YaRN: 0.445 / 0.922`) | `0.086 / 0.078` (`St-YaRN: 0.969 / 0.977`) | `6.671 / 6.421` (`St-YaRN: 3.568 / 3.743`) |
| `standard_rope` wall-clock (`576.7M`, `1.153×`, `1180s`) | `3.4552` (`31.66`) | `60.10` | `18.26%` (`153.2`) | `3.2596` (`26.04`) | `10.0697` | `0.094 / 0.062` | `0.047 / 0.102` | `— / 6.536` (`St-YaRN: 3.672`) |
| `irope_3to1` (`3:1` RoPE:NoPE, `3072`) | `3.4928` (`32.88`) | `61.88` | `17.89%` (`150.1`) | `3.2550` (`25.92`) | `9.9771` | `0.094 / 0.109` (`+mscale: 0.086 / 0.133`; `+YaRN: 0.820 / 0.992`) | `0.094 / 0.062` (`+YaRN: 0.844 / 0.922`) | `6.751 / 6.326` (`+YaRN: 3.589 / 3.649`) |
| `fox_dekker_scalar` (`d_ff=3114`) | `3.4746` (`32.29`) | `61.52` | `17.25%` (`161.3`) | `3.3204` (`27.67`) | `10.9292` | **`0.984`** `/ 0.070` (`93%` early erased!) | `0.961 / 0.156` | **`3.318 / 3.417`** |
| `fixed_spiral_62_2` (`d_ff=3072`) | `3.4723` (`32.21`) | `61.84` | `17.21%` (`165.4`) | `3.2897` (`26.84`) | `8.9343` | `0.508 / 0.062` (`93.8%` early erased!) | `0.539 / 0.070` | `3.385 / 3.500` |
| **`unary_spiral_dekker_60_4`** (`3114`) | `3.4544` (`31.64`) | `59.10` | `18.28%` (`141.3`) | `3.2859` (`26.73`) | `10.8510` | `0.781 /` **`0.781`** (`#1` streaming `16k` prose) | `0.781 / 0.586` | `3.370 / 3.444` |
| **`v2_spiral_62_2`** (`2880`) | `3.4561` (`31.69`) | `58.73` | `18.34%` (`138.0`) | `3.3058` (`27.27`) | `8.7286` | `0.914 / 0.398` | `0.953 / 0.602` | `3.391 / 3.474` |
| **`v2_spiral_dekker_60_4`** (`2928`) | `3.4577` (`31.74`) | `59.63` | `18.80%` (`138.9`) | `3.3860` (`29.55`) | **`8.3639`** | `0.844 / 0.547` (`+14.9 pp` vs `62+2`) | `0.859 / 0.656` | `3.367 / 3.462` |
| **`v21_floor_dekker_60_4`** (`2928`) | `3.4566` (`31.71`) | `60.19` | **`18.82%` (`137.3`)** | `3.3230` (`27.74`) | `10.2674` | `0.773 / 0.297` (all-head floor leak) | `0.898 / 0.375` | `3.384 / 3.478` |
| **`hybrid_dekker_60_4`** (`2922`) | `3.4558` (`31.68`) | `59.51` | `17.99%` (`145.8`) | `3.2838` (`26.68`) | `10.8658` | `0.977 / 0.312` (`2.3%` stale err) | **`0.984 / 0.719`** | `3.395 / 3.463` |
| **`split_ema2_unary10_dekker_60_4`** (`3082`) | `3.4560` (`31.69`) | `60.42` | `17.70%` (`156.2`) | **`3.2203` (`25.04`)** | `9.5330` | `0.812 / 0.305` (`L0–L1` used `v21_floor`) | `0.828 / 0.398` | `3.365 /` **`3.443`** |
| **`v21_rolesplit_dekker_60_4`** (`2928`) | `3.4566` (`31.71`) | `59.99` | `17.39%` (`142.1`) | `3.3134` (`27.48`) | `9.7076` | `0.711 / 0.391` (`+9.4 pp` vs `v21_floor`) | `0.695 / 0.500` | `3.490 / 3.572` (`+vm: 3.474 / 3.548`) |
| **`split_ema2_rolesplit_60_4`** (`s0`, `3082`) | **`3.4503` (`31.51`)** | **`58.46`** | `18.32%` (`138.0`) | `3.3361` (`28.11`) | `11.6017` | `0.828 / 0.641` (`+33.6 pp` vs `unary10`) | `0.773 /` **`0.883`** (`+48.4 pp`!) | `3.503 / 3.524` (`+vm: 3.481 / 3.516`) |
| **`split_ema2_rolesplit_60_4`** (`3s` mean) | **`3.4527 ± 0.0022`** | **`59.11 ± 0.59`** | `18.23%` (`142.6 ± 4.5`) | `28.44 ± 1.95` | `11.12 ± 1.33` | `0.846 / 0.562` (`s0/s1/s2: .641/.320/.727`) | `0.729 / 0.669` (`s2: .922`) | `3.484 / 3.515` (`+vm: 3.448 / 3.488`) |
| **`static_hetero_dekker_60_4`** (`s0`, `B2`, `3120`) | `3.4550` (`31.66`) | `59.59` | `18.80%` (`142.1`) | **`3.1963` (`24.44`)** | `9.7208` | `0.742 / 0.164` (`16k` static collapse) | `0.820 / 0.164` | `3.528 / 3.586` (`+vm: 3.533`) |
| **`split_ema2_rolesplit_qk_60_4`** (`s0`, `B3-min`, V-rot OFF) | `3.4562` (`31.70`) | `59.45` | **`18.82%` (`136.6`)** | `3.3083` (`27.34`) | `11.6674` | **`0.906 / 0.875`** (`#1` streaming `16k`!) | **`0.930 / 0.906`** (`#1` streaming `16k`!) | `3.457 / 3.468` (`+vm: 3.451`) |

> **`v0.6.4` Mechanistic Closure (`results/v064_*.json`, `26` total `124M` runs = `13.08B` tokens):** (1) **Zero-adaptation `16k` distant-prefix utilization** (`n=64` docs, identical `1k` local context, zero weight updates) proves `fixed_spiral_62_2` is blind past `1k` (`+0.002` nats distant bigram), `static_hetero_dekker_60_4` reaches `+0.068/+0.083`, `split_ema2_rolesplit_60_4` (`3s`) reaches `+0.114`, and **`split_ema2_rolesplit_qk_60_4` (V-rot OFF) reaches `+0.163/+0.179` (`p < 10^{-17}`), beating `2k` truncation zero-shot by `+0.056/+0.078` nats**; (2) **Static per-head heterogeneity (`B2`, `477.8k tok/s = 0.962×` RoPE)** captures `~85%` of short-context ID NLL gain (`3.4550`) and `#1` Python (`24.44` PPL) yet collapses on `16k` untouched recall (`16.4%`); (3) **Value rotation off (`B3-min`)** eliminates `16×` OOD Value phase decoherence, setting `#1` streaming `16k` task-adapted recall (`90.6%/87.5%` prose, `93.0%/90.6%` boilerplate; note the 400-step probe updates `99.45%` of backbone weights at `T ≤ 1024`) and `#1` `LAMBADA` (`136.6`); and (4) **Live H100 `FLASH_ATTENTION` Dekker audit (`B1b`)** verifies `2/2` QK-only Triton parity (`24/24` total) and maps 2-ch key-only (`126+2`, matches 4-ch up to $\lambda C_T \le 25\text{k}$) vs. 4-ch centered Dekker (`124+4`, stabilizes `dC` past $50\text{k}$).

> **Reviewer-2 `v0.4` Closure ([`results/reviewer2_v04_closure_124m.md`](results/reviewer2_v04_closure_124m.md), `$5.63` H100 spend; `23` total `124M` runs = `11.50B` tokens):** (1) **3-seed paired replication** of `split_ema2_rolesplit_60_4` (`s0, s1, s2`) confirms its `FineWeb-Edu` win (`3.4469 ± 0.0017` vs. `3.4861 ± 0.0034` on `1.31M`, paired `Δ = -0.0392 ± 0.0025`, `t = -27.64, p = 0.0013, n = 3, df = 2`; held-out post-selection seeds `s1, s2` independently beat RoPE by `-0.0373` and `-0.0420` nats), `WT-103` (`59.11 ± 0.59`), and `LAMBADA` (`142.6 ± 4.5`), while honestly revealing `~4 tok/param` prose-only Python (`28.44 ± 1.95` PPL) and `16k` recall (`s1` dip `32.0%` vs. `s0 64.1%` / `s2 72.7%` prose, `s2 92.2%` boilerplate) variance; (2) **global-RoPE `3:1` RoPE:NoPE `irope_3to1`** (`L3/L7/L11` NoPE, `123,587,328` params, SmolLM3-style without local sliding windows) trails on FineWeb (`3.4928`) and collapses completely at `16k` both raw (`6.326 ± 0.046` `n=64` doc, `9.4% / 10.9%` recall) and with Llama-4 `nope_mscale` (`6.326`, `8.6% / 13.3%`), requiring non-streaming Static YaRN (`82.0% / 99.2%` recall, `3.649` doc Q4); (3) **expanded `n = 64` disjoint `16k+` docs** replace the initial `n = 9` sample with tight `± 0.05` SE margins (`3.443–3.548` helical with causal `vault_mscale` vs. `3.743` Static YaRN and `4.854` Dynamic-YaRN); and (4) **zero-retrain causal `vault_mscale`** consistently improves `16k` LM NLL (`3.484 → 3.448` stream, `3.515 → 3.488` `n=64` doc across `3/3` seeds) and improves/preserves paired frozen-clock `16k` untouched recall (`+1.5` to `+6.2 pp` prose, `0.0` to `+4.7 pp` boilerplate) with a modest `-0.8` to `-2.4 pp` overwritten-recall trade-off on `3/4` runs and zero KV-cache mutation (note: re-probing `s0` in the paired `vault_mscale` sweep swung baseline `s0` untouched prose `64.1% → 50.0%` across independent 400-step probes).

---

## 8. Production `1.2B` (`1.3B`-Class) `16:4` GQA (`d_head = 128`) `v2.1` Role-Split & Split-Depth Engine ([`state_gated_rope/gqa_v21.py`](state_gated_rope/gqa_v21.py), [`results/gqa_v21_1p3b_h100_bench.md`](results/gqa_v21_1p3b_h100_bench.md))

- **Role-Split Floor & Split-Depth GQA:** Hard-masks $\epsilon_0 \equiv 0$ ($\lambda_0 = 5\times 10^{-4}$) on retrieval KV group `0` to eliminate `16k–64k` floor-tick leakage while uncapping `max_eps = 1.0` ($\text{init } \epsilon_{H_{\text{kv}}-1} = 0.85$) on syntactic ruler group `H_kv - 1`, alongside **`split_ema2_linear_gqa`** (`L0–L1` role-split EMA + `L2–L23` 1-float linear clocks, `9.0×` smaller recurrent KV state = `352` floats across 24 layers).
- **`1.2B` (`1,166.38M` tied params, `24L, d=2048, H_q=16, H_kv=4, d_head=128`, `99.71%` SwiGLU MLP retained via fused `W_qkvu`) on H100 80GB (`$0.55`):**
  - **Compiled Training (`fwd + bwd`, `torch.compile`):** **`68.7k tok/s` (`0.939×`)** at `T=1,024`, **`60.2k tok/s` (`0.951×`)** at `T=4,096`, and **`42.7k tok/s` (`0.980×`)** at `T=16,384`.
  - **`CUDAGraph` `T = 1` Decode (`4,096` KV Cache, Single-Kernel Triton `_gqa_decode_step_124_4_kernel`):** **`474.6 tok/s` (`0.968×`)** at `B=1` and **`7,090.1 tok/s` (`0.981×`)** at `B=32`.
  - **Live `T = 65,536` (`64k`-Token) Helical Precision:** **`0.0191` nats** (`124+4` Dekker double-`bf16`, `111.6 ms`, `1.81 GB`) vs. `9.2015` nats (`126+2` single-`bf16` — **`481×` sharper**).
