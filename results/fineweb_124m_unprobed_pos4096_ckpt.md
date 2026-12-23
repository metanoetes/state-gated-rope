# State-Gated RoPE — 12-Layer BPE Results (`mode=confirmatory_500m`)

- Total GPU/wall time: `1418.7s` (estimated Modal H100 spend: **`$3.09`** / `$30.00` free credit)

## 1. Language Modeling Perplexity & Throughput

| Arm | Seed | Params | d_ff | Val Loss (nats) | Val PPL | tok_per_sec_T1024 | tok_per_sec_T4096 | eager_tok_per_sec_T1024 | eager_tok_per_sec_T4096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 0 | 123,587,328 | 3072 | 3.4808 | 32.49 | 499,293 | 391,385 | 251,964 | 227,181 |
| `v2_spiral_62_2` | 0 | 123,587,760 | 2880 | 3.4505 | 31.52 | 441,243 | 360,011 | 210,664 | 192,910 |

## 1b. Unprobed Natural Per-Position LM Loss `L(t)` (Pre-Probe)

| Arm (Seed) | Stream Q1 (`1..1k`) | Stream Q2 (`1k..2k`) | Stream Q3 (`2k..3k`) | Stream Q4 (`3k..4k`) | Single-Doc Q1..Q4 |
|---|---:|---:|---:|---:|---|
| `standard_rope` (s0) | 3.4932 | 4.4962 | 5.6843 | 5.9661 | `3.4924 / 4.3994 / 5.3622 / 5.6354` |
| `v2_spiral_62_2` (s0) | 3.4656 | 3.4361 | 3.4230 | 3.4334 | `3.4601 / 3.4783 / 3.4899 / 3.4656` |

## 2. Real-Prose Long-Context KV-Overwrite Accuracy

| Arm (Seed) | T1024_prose_overwritten_acc | T1024_prose_untouched_acc | T1024_boilerplate_overwritten_acc | T1024_boilerplate_untouched_acc | T2048_prose_overwritten_acc | T2048_prose_untouched_acc | T2048_boilerplate_overwritten_acc | T2048_boilerplate_untouched_acc | T4096_prose_overwritten_acc | T4096_prose_untouched_acc | T4096_boilerplate_overwritten_acc | T4096_boilerplate_untouched_acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` (s0) | 0.977 | 0.918 | 0.969 | 0.887 | 0.305 | 0.367 | 0.211 | 0.223 | 0.180 | 0.121 | 0.148 | 0.098 |
| `v2_spiral_62_2` (s0) | 0.988 | 1.000 | 0.992 | 1.000 | 0.852 | 0.996 | 0.898 | 0.996 | 0.848 | 0.961 | 0.801 | 0.981 |

### Overwritten-Key Stale-Memory Error Rate (Lower is Better)

| Arm (Seed) | T1024_prose_overwritten_stale_err | T1024_boilerplate_overwritten_stale_err | T2048_prose_overwritten_stale_err | T2048_boilerplate_overwritten_stale_err | T4096_prose_overwritten_stale_err | T4096_boilerplate_overwritten_stale_err |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` (s0) | 0.019 | 0.023 | 0.465 | 0.441 | 0.344 | 0.328 |
| `v2_spiral_62_2` (s0) | 0.012 | 0.008 | 0.148 | 0.098 | 0.148 | 0.191 |

## 3. 12-Layer Clock Odometer Diagnostics

### `v2_spiral_62_2` (seed=0) — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.587 | 0.188 | 1.107× | `healthy_odometer` |
| L1 | 0.468 | 0.178 | 1.099× | `healthy_odometer` |
| L2 | 0.492 | 0.196 | 1.231× | `healthy_odometer` |
| L3 | 0.431 | 0.215 | 1.360× | `healthy_odometer` |
| L4 | 0.285 | 0.181 | 1.521× | `healthy_odometer` |
| L5 | 0.262 | 0.163 | 1.527× | `healthy_odometer` |
| L6 | 0.265 | 0.156 | 1.322× | `healthy_odometer` |
| L7 | 0.188 | 0.141 | 1.408× | `healthy_odometer` |
| L8 | 0.204 | 0.158 | 1.432× | `healthy_odometer` |
| L9 | 0.135 | 0.137 | 1.936× | `healthy_odometer` |
| L10 | 0.181 | 0.160 | 1.490× | `healthy_odometer` |
| L11 | 0.211 | 0.154 | 1.339× | `healthy_odometer` |
