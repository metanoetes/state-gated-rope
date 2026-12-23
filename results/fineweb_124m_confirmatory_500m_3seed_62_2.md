# State-Gated RoPE — 12-Layer BPE Results (`mode=confirmatory_500m`)

- Total GPU/wall time: `1416.1s` (estimated Modal H100 spend: **`$7.80`** / `$30.00` free credit)

## 1. Language Modeling Perplexity & Throughput

| Arm | Seed | Params | d_ff | Val Loss (nats) | Val PPL | tok_per_sec_T1024 | tok_per_sec_T4096 | eager_tok_per_sec_T1024 | eager_tok_per_sec_T4096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 1 | 123,587,328 | 3072 | 3.4852 | 32.63 | 499,939 | 402,942 | 250,231 | 226,022 |
| `standard_rope` | 2 | 123,587,328 | 3072 | 3.4899 | 32.78 | 493,951 | 398,987 | 251,662 | 227,106 |
| `v2_spiral_62_2` | 0 | 123,587,760 | 2880 | 3.4536 | 31.61 | 438,060 | 357,974 | 211,038 | 193,710 |
| `v2_spiral_62_2` | 1 | 123,587,760 | 2880 | 3.4541 | 31.63 | 440,744 | 359,763 | 211,409 | 194,156 |
| `v2_spiral_62_2` | 2 | 123,587,760 | 2880 | 3.4512 | 31.54 | 443,322 | 359,702 | 212,785 | 195,393 |

## 2. Real-Prose Long-Context KV-Overwrite Accuracy

| Arm (Seed) | T1024_prose_overwritten_acc | T1024_prose_untouched_acc | T1024_boilerplate_overwritten_acc | T1024_boilerplate_untouched_acc | T2048_prose_overwritten_acc | T2048_prose_untouched_acc | T2048_boilerplate_overwritten_acc | T2048_boilerplate_untouched_acc | T4096_prose_overwritten_acc | T4096_prose_untouched_acc | T4096_boilerplate_overwritten_acc | T4096_boilerplate_untouched_acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` (s1) | 0.984 | 0.938 | 0.984 | 0.930 | 0.383 | 0.523 | 0.410 | 0.434 | 0.172 | 0.117 | 0.144 | 0.144 |
| `standard_rope` (s2) | 0.992 | 0.965 | 0.981 | 0.957 | 0.129 | 0.395 | 0.148 | 0.312 | 0.082 | 0.188 | 0.070 | 0.184 |
| `v2_spiral_62_2` (s0) | 0.981 | 0.996 | 0.992 | 0.996 | 0.926 | 1.000 | 0.969 | 0.988 | 0.879 | 0.891 | 0.883 | 0.934 |
| `v2_spiral_62_2` (s1) | 0.938 | 1.000 | 0.965 | 1.000 | 0.914 | 0.992 | 0.867 | 1.000 | 0.840 | 0.961 | 0.844 | 0.984 |
| `v2_spiral_62_2` (s2) | 0.992 | 0.988 | 0.984 | 1.000 | 0.906 | 0.953 | 0.945 | 0.992 | 0.840 | 0.840 | 0.875 | 0.914 |

### Overwritten-Key Stale-Memory Error Rate (Lower is Better)

| Arm (Seed) | T1024_prose_overwritten_stale_err | T1024_boilerplate_overwritten_stale_err | T2048_prose_overwritten_stale_err | T2048_boilerplate_overwritten_stale_err | T4096_prose_overwritten_stale_err | T4096_boilerplate_overwritten_stale_err |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` (s1) | 0.012 | 0.016 | 0.527 | 0.492 | 0.453 | 0.430 |
| `standard_rope` (s2) | 0.008 | 0.019 | 0.699 | 0.668 | 0.457 | 0.363 |
| `v2_spiral_62_2` (s0) | 0.019 | 0.008 | 0.074 | 0.031 | 0.117 | 0.105 |
| `v2_spiral_62_2` (s1) | 0.062 | 0.035 | 0.082 | 0.121 | 0.156 | 0.152 |
| `v2_spiral_62_2` (s2) | 0.008 | 0.016 | 0.090 | 0.043 | 0.144 | 0.125 |

## 3. 12-Layer Clock Odometer Diagnostics

### `v2_spiral_62_2` (seed=0) — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.581 | 0.206 | 1.088× | `healthy_odometer` |
| L1 | 0.436 | 0.172 | 1.115× | `healthy_odometer` |
| L2 | 0.471 | 0.204 | 1.278× | `healthy_odometer` |
| L3 | 0.411 | 0.208 | 1.372× | `healthy_odometer` |
| L4 | 0.313 | 0.178 | 1.394× | `healthy_odometer` |
| L5 | 0.278 | 0.172 | 1.442× | `healthy_odometer` |
| L6 | 0.272 | 0.172 | 1.532× | `healthy_odometer` |
| L7 | 0.237 | 0.151 | 1.247× | `healthy_odometer` |
| L8 | 0.220 | 0.166 | 1.511× | `healthy_odometer` |
| L9 | 0.197 | 0.156 | 1.413× | `healthy_odometer` |
| L10 | 0.151 | 0.135 | 1.523× | `healthy_odometer` |
| L11 | 0.254 | 0.170 | 1.307× | `healthy_odometer` |

### `v2_spiral_62_2` (seed=1) — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.573 | 0.211 | 1.057× | `healthy_odometer` |
| L1 | 0.529 | 0.174 | 1.118× | `healthy_odometer` |
| L2 | 0.412 | 0.210 | 1.342× | `healthy_odometer` |
| L3 | 0.368 | 0.174 | 1.275× | `healthy_odometer` |
| L4 | 0.349 | 0.196 | 1.456× | `healthy_odometer` |
| L5 | 0.222 | 0.158 | 1.432× | `healthy_odometer` |
| L6 | 0.190 | 0.173 | 1.725× | `healthy_odometer` |
| L7 | 0.128 | 0.128 | 1.425× | `healthy_odometer` |
| L8 | 0.187 | 0.159 | 1.451× | `healthy_odometer` |
| L9 | 0.242 | 0.136 | 1.115× | `healthy_odometer` |
| L10 | 0.184 | 0.140 | 1.297× | `healthy_odometer` |
| L11 | 0.213 | 0.155 | 1.308× | `healthy_odometer` |

### `v2_spiral_62_2` (seed=2) — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.596 | 0.199 | 1.085× | `healthy_odometer` |
| L1 | 0.447 | 0.165 | 1.145× | `healthy_odometer` |
| L2 | 0.431 | 0.188 | 1.242× | `healthy_odometer` |
| L3 | 0.310 | 0.183 | 1.478× | `healthy_odometer` |
| L4 | 0.346 | 0.190 | 1.262× | `healthy_odometer` |
| L5 | 0.256 | 0.159 | 1.469× | `healthy_odometer` |
| L6 | 0.200 | 0.139 | 1.315× | `healthy_odometer` |
| L7 | 0.198 | 0.166 | 1.629× | `healthy_odometer` |
| L8 | 0.237 | 0.168 | 1.377× | `healthy_odometer` |
| L9 | 0.150 | 0.137 | 1.518× | `healthy_odometer` |
| L10 | 0.190 | 0.149 | 1.366× | `healthy_odometer` |
| L11 | 0.261 | 0.157 | 1.183× | `healthy_odometer` |
