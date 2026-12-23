# State-Gated RoPE — 12-Layer BPE Results (`mode=confirmatory_500m`)

- Total GPU/wall time: `1586.0s` (estimated Modal H100 spend: **`$6.40`** / `$30.00` free credit)

## 1. Language Modeling Perplexity & Throughput

| Arm | Params | d_ff | Val Loss (nats) | Val PPL | tok_per_sec_T1024 | eager_tok_per_sec_T1024 | tok_per_sec_T4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 123,587,328 | 3072 | 3.4833 | 32.57 | 496,879 | 251,285 | 226,674 |
| `unary_gated_qk` | 123,587,472 | 3066 | 3.4847 | 32.61 | 454,107 | 176,736 | 164,232 |
| `flash_scalar_forget` | 123,587,760 | 2880 | 3.5000 | 33.12 | 415,695 | 179,766 | 123,316 |
| `v2_spiral_qkv` | 123,587,760 | 2880 | 3.4494 | 31.48 | 372,977 | 131,731 | 98,524 |

## 2. Real-Prose Long-Context KV-Overwrite Accuracy

| Arm | T1024_prose_overwritten_acc | T1024_prose_untouched_acc | T1024_boilerplate_overwritten_acc | T1024_boilerplate_untouched_acc | T2048_prose_overwritten_acc | T2048_prose_untouched_acc | T2048_boilerplate_overwritten_acc | T2048_boilerplate_untouched_acc | T4096_prose_overwritten_acc | T4096_prose_untouched_acc | T4096_boilerplate_overwritten_acc | T4096_boilerplate_untouched_acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 1.000 | 0.996 | 1.000 | 0.992 | 0.231 | 0.480 | 0.231 | 0.430 | 0.156 | 0.270 | 0.113 | 0.270 |
| `unary_gated_qk` | 0.984 | 0.961 | 0.977 | 0.957 | 0.781 | 0.660 | 0.852 | 0.566 | 0.469 | 0.406 | 0.469 | 0.184 |
| `flash_scalar_forget` | 0.938 | 0.996 | 0.969 | 0.981 | 0.633 | 0.734 | 0.648 | 0.727 | 0.559 | 0.227 | 0.543 | 0.172 |
| `v2_spiral_qkv` | 0.992 | 0.984 | 0.977 | 0.988 | 0.949 | 0.984 | 0.961 | 0.988 | 0.812 | 0.953 | 0.785 | 0.945 |

### Overwritten-Key Stale-Memory Error Rate (Lower is Better)

| Arm | T1024_prose_overwritten_stale_err | T1024_boilerplate_overwritten_stale_err | T2048_prose_overwritten_stale_err | T2048_boilerplate_overwritten_stale_err | T4096_prose_overwritten_stale_err | T4096_boilerplate_overwritten_stale_err |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 0.000 | 0.000 | 0.668 | 0.637 | 0.449 | 0.398 |
| `unary_gated_qk` | 0.016 | 0.019 | 0.148 | 0.070 | 0.363 | 0.258 |
| `flash_scalar_forget` | 0.062 | 0.031 | 0.297 | 0.277 | 0.250 | 0.266 |
| `v2_spiral_qkv` | 0.008 | 0.023 | 0.051 | 0.035 | 0.176 | 0.199 |

## 3. 12-Layer Clock Odometer Diagnostics

### `unary_gated_qk` — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.525 | 0.265 | 1.076× | `healthy_odometer` |
| L1 | 0.710 | 0.113 | 1.007× | `healthy_odometer` |
| L2 | 0.754 | 0.118 | 1.013× | `healthy_odometer` |
| L3 | 0.595 | 0.161 | 1.111× | `healthy_odometer` |
| L4 | 0.531 | 0.194 | 1.137× | `healthy_odometer` |
| L5 | 0.573 | 0.202 | 1.192× | `healthy_odometer` |
| L6 | 0.478 | 0.195 | 1.273× | `healthy_odometer` |
| L7 | 0.570 | 0.197 | 1.230× | `healthy_odometer` |
| L8 | 0.396 | 0.207 | 1.383× | `healthy_odometer` |
| L9 | 0.325 | 0.210 | 1.371× | `healthy_odometer` |
| L10 | 0.322 | 0.165 | 1.309× | `healthy_odometer` |
| L11 | 0.409 | 0.184 | 1.120× | `healthy_odometer` |

### `flash_scalar_forget` — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.725 | 0.168 | 1.016× | `healthy_odometer` |
| L1 | 0.565 | 0.142 | 1.051× | `healthy_odometer` |
| L2 | 0.565 | 0.168 | 1.078× | `healthy_odometer` |
| L3 | 0.513 | 0.169 | 1.116× | `healthy_odometer` |
| L4 | 0.312 | 0.183 | 1.341× | `healthy_odometer` |
| L5 | 0.333 | 0.174 | 1.276× | `healthy_odometer` |
| L6 | 0.303 | 0.189 | 1.247× | `healthy_odometer` |
| L7 | 0.274 | 0.195 | 1.248× | `healthy_odometer` |
| L8 | 0.233 | 0.160 | 1.264× | `healthy_odometer` |
| L9 | 0.199 | 0.173 | 1.471× | `healthy_odometer` |
| L10 | 0.165 | 0.134 | 1.224× | `healthy_odometer` |
| L11 | 0.165 | 0.136 | 1.338× | `healthy_odometer` |

### `v2_spiral_qkv` — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.570 | 0.206 | 1.084× | `healthy_odometer` |
| L1 | 0.469 | 0.194 | 1.204× | `healthy_odometer` |
| L2 | 0.447 | 0.193 | 1.285× | `healthy_odometer` |
| L3 | 0.450 | 0.210 | 1.298× | `healthy_odometer` |
| L4 | 0.342 | 0.186 | 1.461× | `healthy_odometer` |
| L5 | 0.254 | 0.155 | 1.326× | `healthy_odometer` |
| L6 | 0.254 | 0.162 | 1.470× | `healthy_odometer` |
| L7 | 0.242 | 0.169 | 1.373× | `healthy_odometer` |
| L8 | 0.213 | 0.148 | 1.396× | `healthy_odometer` |
| L9 | 0.149 | 0.126 | 1.486× | `healthy_odometer` |
| L10 | 0.192 | 0.137 | 1.280× | `healthy_odometer` |
| L11 | 0.227 | 0.172 | 1.413× | `healthy_odometer` |
