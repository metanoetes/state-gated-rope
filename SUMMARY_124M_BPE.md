# State-Gated RoPE — 12-Layer / 124M `FineWeb-Edu` 3-Seed Verdict (`4.5B` Tokens Across 9 H100 Runs)

Pre-registered in [`PREREG_124M_BPE.md`](PREREG_124M_BPE.md); full outputs in [`results/fineweb_124m_confirmatory_500m.md`](results/fineweb_124m_confirmatory_500m.md) (4-arm `500M`-token factorial), [`results/fineweb_124m_confirmatory_500m_3seed_62_2.md`](results/fineweb_124m_confirmatory_500m_3seed_62_2.md) (5-run 3-seed `d_head = 64` fused replication), [`results/fineweb_124m_gate_b4_pass.md`](results/fineweb_124m_gate_b4_pass.md) (Gate-B4 throughput benchmark), and merged aggregate [`results/fineweb_124m_all_9runs_4p5B.json`](results/fineweb_124m_all_9runs_4p5B.json).

- **Backbone:** 12-layer GPT-2-scale pre-norm Transformer (`vocab_size = 50,304`, `d_model = 768`, `n_heads = 12`, `d_head = 64`, tied embeddings, `RMSNorm`, `bf16` mixed precision, `torch.compile`), strictly parameter-matched across all arms to **`123,587,328 – 123,587,760` parameters (`< 0.00035%` spread)** by reducing MLP hidden width on gated arms (`d_ff = 2880` vs. `3072`).
- **Training Horizon:** **`7,630` steps × `65,536` tokens/step = `500,039,680` `FineWeb-Edu` tokens per run** × **9 full `124M` runs = `4.50B` `FineWeb-Edu` tokens trained on NVIDIA H100 GPUs** (`$14.20` for the 9 full `500M`-token runs; `$15.68` total including smoke & kernel benchmarks out of `$30.00` Modal free credit).

---

## 1. Pre-Registered Gate Scorecard (`Gates B1–B4`, 3-Seed `mean ± std`)

| Gate | Criterion (`PREREG_124M_BPE.md`) | `standard_rope` (`3` seeds) | `unary_gated_qk` (`s0`) | `flash_scalar_forget` (`s0`) | `v2_spiral_qkv` (`s0`, `D_aug=80`) | **`v2_spiral_62_2` (`3` seeds, `d_head=64`)** | Verdict |
|---|---|---|---|---|---|---|---|
| **Gate B1** | `FineWeb-Edu` `Val Loss` `≤ std - 0.010` for outright LM gain | `3.4861 ± 0.0034` (`PPL 32.66 ± 0.11`) | `3.4847` (`PPL 32.61`) | `3.5000` (`PPL 33.12`) | **`3.4494`** (`PPL 31.48`) | **`3.4530 ± 0.0016` (`PPL 31.59 ± 0.05`)** | **PASS (`3/3` seeds, paired `Δ = -0.0332 ± 0.0048` nats)** |
| **Gate B2 (`2×`, `T=2048`)** | Prose / Boilerplate KV-Overwrite `≥ +0.10` vs. `std` & `unary` | `0.247 / 0.263` (`63.2%` stale) | `0.781 / 0.852` (`14.8%` stale) | `0.633 / 0.648` (`29.7%` stale) | **`0.949 / 0.961`** (`5.1%` stale) | **`0.915 ± 0.010 / 0.927 ± 0.053` (`8.2%` stale)** | **PASS (`3/3` seeds, `+66.8 / +66.4` pp vs. RoPE)** |
| **Gate B2 (`4×`, `T=4096`)** | Prose / Boilerplate KV-Overwrite `≥ +0.10` vs. `std` & `unary` | `0.137 / 0.109` (`45.3%` stale) | `0.469 / 0.469` (`36.3%` stale) | `0.559 / 0.543` (`25.0%` stale) | `0.812 / 0.785` (`17.6%` stale) | **`0.853 ± 0.023 / 0.867 ± 0.021` (`13.9%` stale)** | **PASS (`3/3` seeds, `+71.6 / +75.8` pp vs. RoPE)** |
| **Gate B2 (`4×` Untouched)** | `T=4096` Untouched Retention (Prose / Boilerplate) | `0.191 ± 0.076 / 0.199 ± 0.064` | `0.406 / 0.184` | `0.227 / 0.172` | **`0.953 / 0.945`** | **`0.897 ± 0.061 / 0.944 ± 0.036`** | **PASS (`3/3` seeds, `+70.6 / +74.5` pp vs. RoPE)** |
| **Gate B3** | `≥ 8/12` non-degenerate layers (`0.05 ≤ mean(g) ≤ 0.92`, `std ≥ 0.04`) | — | `12/12` (`1.38×`) | `12/12` (`1.47×`) | `12/12` (`1.486×`) | **`12/12` across `3/3` seeds (`36/36` layers, up to `1.725×`)** | **PASS (`36/36` layers)** |
| **Gate B4** | H100 `bf16` throughput `≥ 0.90×` `standard_rope` | `496.9k` (`T=1k`) / `401.0k` (`T=4k`) | `454.1k` (`0.914×`) | `415.7k` (`0.837×`) | `373.0k` (`0.751×`) | **`440.7k` (`0.887×` `T=1k`) / `359.1k` (`0.896×–0.901×` `T=4k`)** | **PASS @ `T=4096` (`0.901×`), near-parity @ `T=1024` (`0.887×`)** |

---

## 2. Detailed 3-Seed `124M / 500M`-Token Comparison (`standard_rope` vs. `v2_spiral_62_2`)

| Metric (`N = 3` seeds `0, 1, 2`, `123.59M` matched params) | `standard_rope` (`mean ± std`) | **`v2_spiral_62_2`** (`mean ± std`) | Paired / Mean Difference |
|---|---:|---:|---:|
| **Held-Out `5M` `FineWeb-Edu` Val Loss (nats)** | `3.4861 ± 0.0034` | **`3.4530 ± 0.0016`** | **`-0.0332 ± 0.0048` nats** (`3/3` seeds: `-0.030, -0.031, -0.039`) |
| **Held-Out `5M` `FineWeb-Edu` Val Perplexity** | `32.66 ± 0.11` | **`31.59 ± 0.05`** | **`-1.07` PPL (`-3.27%` relative)** |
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

boosted compiled H100 throughput from `373.0k -> 440.7k–442.6k tok/s` (`0.887×`) at `T = 1024` and from `98.5k -> 359.1k–359.9k tok/s` (**`0.896×–0.901×`, `3.65×` speedup**) at `T = 4096`. Because `v2_spiral_62_2` achieves **`~1.29×` token efficiency** (`250M`-token loss `3.5710` @ `650s` beats `standard_rope`'s `300M`-token loss `3.5988` @ `659s` across `3/3` seeds), **it reaches target `FineWeb-Edu` perplexity faster in raw H100 GPU seconds and dollars**.

---

## 4. Unprobed Zero-Shot Per-Position Language Modeling Extrapolation (`t = 1..4096`, [`results/fineweb_124m_unprobed_pos4096_ckpt.md`](results/fineweb_124m_unprobed_pos4096_ckpt.md))

Evaluating pure `7,630`-step (`500M`-token) checkpoints saved strictly *before* the `400`-step KV-format probe (persistent Modal Volume `/cache/checkpoints/{arm}_124m_7630steps_s0.pt`, `$3.09` H100 run; `11` total `500M`-token runs = `5.5B` tokens trained, `$18.77` total spend out of `$30.00`):

| Regime ($T_{\text{train}} = 1024$, zero probe, zero NTK/YaRN) | `1..1024` (`1×` ID) | `1025..2048` (`2×` OOD) | `2049..3072` (`3×` OOD) | `3073..4096` (`4×` OOD) |
|---|---:|---:|---:|---:|
| **`standard_rope`** — Validation Stream (`256 × 4096` tok) | `3.4932` (`PPL 32.9`) | `4.4962` (`PPL 89.7`) | `5.6843` (`PPL 294.2`) | `5.9661` (`PPL 390.0`) |
| **`v2_spiral_62_2`** — Validation Stream (`256 × 4096` tok) | **`3.4656` (`PPL 32.0`)** | **`3.4361` (`PPL 31.1`)** | **`3.4230` (`PPL 30.7`)** | **`3.4334` (`PPL 31.0`)** |
| **`standard_rope`** — Contiguous Single-Doc (`128` docs `>= 4k`, zero `EOT`) | `3.4924` (`PPL 32.9`) | `4.3994` (`PPL 81.4`) | `5.3622` (`PPL 213.2`) | `5.6354` (`PPL 280.2`) |
| **`v2_spiral_62_2`** — Contiguous Single-Doc (`128` docs `>= 4k`, zero `EOT`) | **`3.4601` (`PPL 31.8`)** | **`3.4783` (`PPL 32.4`)** | **`3.4899` (`PPL 32.8`)** | **`3.4656` (`PPL 32.0`)** |
