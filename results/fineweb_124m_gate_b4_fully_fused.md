# State-Gated RoPE — 12-Layer BPE Results (`mode=confirmatory_500m`)

- Total GPU/wall time: `180.2s` (estimated Modal H100 spend: **`$0.32`** / `$30.00` free credit)

## 1. Language Modeling Perplexity & Throughput

| Arm | Seed | Params | d_ff | Val Loss (nats) | Val PPL | tok_per_sec_T1024 | tok_per_sec_T4096 | eager_tok_per_sec_T1024 | eager_tok_per_sec_T4096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 0 | 123,587,328 | 3072 | 6.7046 | 816.13 | 506,257 | 405,616 | 252,977 | 227,967 |
| `v2_spiral_62_2` | 0 | 123,587,760 | 2880 | 6.6375 | 763.16 | 441,629 | 357,834 | 209,580 | 192,150 |

## 2. Real-Prose Long-Context KV-Overwrite Accuracy

| Arm (Seed) | T1024_prose_overwritten_acc | T1024_prose_untouched_acc | T1024_boilerplate_overwritten_acc | T1024_boilerplate_untouched_acc | T2048_prose_overwritten_acc | T2048_prose_untouched_acc | T2048_boilerplate_overwritten_acc | T2048_boilerplate_untouched_acc | T4096_prose_overwritten_acc | T4096_prose_untouched_acc | T4096_boilerplate_overwritten_acc | T4096_boilerplate_untouched_acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` (s0) | 0.051 | 0.090 | 0.070 | 0.102 | 0.086 | 0.066 | 0.102 | 0.070 | 0.086 | 0.082 | 0.102 | 0.082 |
| `v2_spiral_62_2` (s0) | 0.090 | 0.090 | 0.090 | 0.078 | 0.082 | 0.090 | 0.078 | 0.051 | 0.078 | 0.086 | 0.098 | 0.094 |

### Overwritten-Key Stale-Memory Error Rate (Lower is Better)

| Arm (Seed) | T1024_prose_overwritten_stale_err | T1024_boilerplate_overwritten_stale_err | T2048_prose_overwritten_stale_err | T2048_boilerplate_overwritten_stale_err | T4096_prose_overwritten_stale_err | T4096_boilerplate_overwritten_stale_err |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` (s0) | 0.258 | 0.219 | 0.219 | 0.164 | 0.324 | 0.332 |
| `v2_spiral_62_2` (s0) | 0.184 | 0.223 | 0.211 | 0.242 | 0.371 | 0.324 |

## 3. 12-Layer Clock Odometer Diagnostics

### `v2_spiral_62_2` (seed=0) — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.529 | 0.148 | 0.988× | `healthy_odometer` |
| L1 | 0.400 | 0.267 | 1.079× | `healthy_odometer` |
| L2 | 0.434 | 0.274 | 1.131× | `healthy_odometer` |
| L3 | 0.413 | 0.274 | 1.213× | `healthy_odometer` |
| L4 | 0.388 | 0.271 | 1.250× | `healthy_odometer` |
| L5 | 0.412 | 0.257 | 1.117× | `healthy_odometer` |
| L6 | 0.387 | 0.261 | 1.132× | `healthy_odometer` |
| L7 | 0.337 | 0.251 | 1.187× | `healthy_odometer` |
| L8 | 0.381 | 0.262 | 1.098× | `healthy_odometer` |
| L9 | 0.370 | 0.252 | 1.169× | `healthy_odometer` |
| L10 | 0.402 | 0.266 | 1.118× | `healthy_odometer` |
| L11 | 0.423 | 0.257 | 1.110× | `healthy_odometer` |
