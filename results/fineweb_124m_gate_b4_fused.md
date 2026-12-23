# State-Gated RoPE — 12-Layer BPE Results (`mode=confirmatory_500m`)

- Total GPU/wall time: `224.6s` (estimated Modal H100 spend: **`$0.61`** / `$30.00` free credit)

## 1. Language Modeling Perplexity & Throughput

| Arm | Seed | Params | d_ff | Val Loss (nats) | Val PPL | tok_per_sec_T1024 | tok_per_sec_T4096 | eager_tok_per_sec_T1024 | eager_tok_per_sec_T4096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 0 | 123,587,328 | 3072 | 6.1265 | 457.83 | 493,899 | 394,676 | 249,388 | 225,301 |
| `v2_spiral_qkv` | 0 | 123,587,760 | 2880 | 5.9685 | 390.92 | 364,731 | 287,251 | 180,105 | 161,123 |
| `v2_spiral_62_2` | 0 | 123,587,760 | 2880 | 5.9591 | 387.27 | 390,600 | 325,872 | 183,000 | 169,891 |

## 2. Real-Prose Long-Context KV-Overwrite Accuracy

| Arm (Seed) | T1024_prose_overwritten_acc | T1024_prose_untouched_acc | T1024_boilerplate_overwritten_acc | T1024_boilerplate_untouched_acc | T2048_prose_overwritten_acc | T2048_prose_untouched_acc | T2048_boilerplate_overwritten_acc | T2048_boilerplate_untouched_acc | T4096_prose_overwritten_acc | T4096_prose_untouched_acc | T4096_boilerplate_overwritten_acc | T4096_boilerplate_untouched_acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` (s0) | 0.094 | 0.082 | 0.078 | 0.113 | 0.066 | 0.082 | 0.090 | 0.066 | 0.113 | 0.082 | 0.082 | 0.062 |
| `v2_spiral_qkv` (s0) | 0.094 | 0.082 | 0.078 | 0.113 | 0.066 | 0.082 | 0.090 | 0.066 | 0.113 | 0.082 | 0.082 | 0.062 |
| `v2_spiral_62_2` (s0) | 0.094 | 0.082 | 0.078 | 0.113 | 0.066 | 0.082 | 0.090 | 0.066 | 0.113 | 0.082 | 0.082 | 0.062 |

### Overwritten-Key Stale-Memory Error Rate (Lower is Better)

| Arm (Seed) | T1024_prose_overwritten_stale_err | T1024_boilerplate_overwritten_stale_err | T2048_prose_overwritten_stale_err | T2048_boilerplate_overwritten_stale_err | T4096_prose_overwritten_stale_err | T4096_boilerplate_overwritten_stale_err |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` (s0) | 0.215 | 0.231 | 0.281 | 0.207 | 0.312 | 0.277 |
| `v2_spiral_qkv` (s0) | 0.215 | 0.231 | 0.281 | 0.207 | 0.312 | 0.277 |
| `v2_spiral_62_2` (s0) | 0.215 | 0.231 | 0.281 | 0.207 | 0.312 | 0.277 |

## 3. 12-Layer Clock Odometer Diagnostics

### `v2_spiral_qkv` (seed=0) — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.525 | 0.180 | 0.991× | `healthy_odometer` |
| L1 | 0.480 | 0.228 | 0.958× | `healthy_odometer` |
| L2 | 0.405 | 0.232 | 1.075× | `healthy_odometer` |
| L3 | 0.385 | 0.220 | 1.111× | `healthy_odometer` |
| L4 | 0.333 | 0.215 | 1.106× | `healthy_odometer` |
| L5 | 0.410 | 0.230 | 1.139× | `healthy_odometer` |
| L6 | 0.386 | 0.222 | 1.125× | `healthy_odometer` |
| L7 | 0.342 | 0.210 | 1.229× | `healthy_odometer` |
| L8 | 0.384 | 0.224 | 1.172× | `healthy_odometer` |
| L9 | 0.369 | 0.222 | 1.228× | `healthy_odometer` |
| L10 | 0.336 | 0.226 | 1.326× | `healthy_odometer` |
| L11 | 0.297 | 0.212 | 1.330× | `healthy_odometer` |

### `v2_spiral_62_2` (seed=0) — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.566 | 0.141 | 1.010× | `healthy_odometer` |
| L1 | 0.491 | 0.240 | 0.932× | `healthy_odometer` |
| L2 | 0.428 | 0.239 | 1.057× | `healthy_odometer` |
| L3 | 0.398 | 0.223 | 1.143× | `healthy_odometer` |
| L4 | 0.374 | 0.222 | 1.149× | `healthy_odometer` |
| L5 | 0.390 | 0.223 | 1.177× | `healthy_odometer` |
| L6 | 0.350 | 0.215 | 1.225× | `healthy_odometer` |
| L7 | 0.367 | 0.205 | 1.143× | `healthy_odometer` |
| L8 | 0.329 | 0.211 | 1.229× | `healthy_odometer` |
| L9 | 0.322 | 0.224 | 1.352× | `healthy_odometer` |
| L10 | 0.292 | 0.218 | 1.367× | `healthy_odometer` |
| L11 | 0.320 | 0.208 | 1.210× | `healthy_odometer` |
