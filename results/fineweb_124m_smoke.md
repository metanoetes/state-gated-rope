# State-Gated RoPE — 12-Layer BPE Results (`mode=smoke`)

- Total GPU/wall time: `133.8s` (estimated Modal H100 spend: **`$0.20`** / `$30.00` free credit)

## 1. Language Modeling Perplexity & Throughput

| Arm | Params | d_ff | Val Loss (nats) | Val PPL | tok_per_sec_T1024 | tok_per_sec_T4096 |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 123,587,328 | 3072 | 7.0843 | 1193.14 | 251,263 | 226,626 |
| `v2_spiral_qkv` | 123,587,760 | 2880 | 6.9145 | 1006.79 | 127,918 | 98,441 |

## 2. Real-Prose Long-Context KV-Overwrite Accuracy

| Arm | T1024_prose_overwritten_acc | T1024_prose_untouched_acc | T1024_boilerplate_overwritten_acc | T1024_boilerplate_untouched_acc | T2048_prose_overwritten_acc | T2048_prose_untouched_acc | T2048_boilerplate_overwritten_acc | T2048_boilerplate_untouched_acc | T4096_prose_overwritten_acc | T4096_prose_untouched_acc | T4096_boilerplate_overwritten_acc | T4096_boilerplate_untouched_acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 0.090 | 0.090 | 0.090 | 0.074 | 0.082 | 0.090 | 0.078 | 0.051 | 0.078 | 0.086 | 0.082 | 0.102 |
| `v2_spiral_qkv` | 0.090 | 0.090 | 0.090 | 0.074 | 0.082 | 0.090 | 0.078 | 0.051 | 0.078 | 0.086 | 0.086 | 0.109 |

### Overwritten-Key Stale-Memory Error Rate (Lower is Better)

| Arm | T1024_prose_overwritten_stale_err | T1024_boilerplate_overwritten_stale_err | T2048_prose_overwritten_stale_err | T2048_boilerplate_overwritten_stale_err | T4096_prose_overwritten_stale_err | T4096_boilerplate_overwritten_stale_err |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 0.184 | 0.223 | 0.211 | 0.250 | 0.371 | 0.324 |
| `v2_spiral_qkv` | 0.184 | 0.223 | 0.211 | 0.250 | 0.371 | 0.344 |

## 3. 12-Layer Clock Odometer Diagnostics

### `v2_spiral_qkv` — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.536 | 0.129 | 0.992× | `healthy_odometer` |
| L1 | 0.476 | 0.271 | 1.101× | `healthy_odometer` |
| L2 | 0.445 | 0.270 | 1.116× | `healthy_odometer` |
| L3 | 0.442 | 0.284 | 1.101× | `healthy_odometer` |
| L4 | 0.425 | 0.279 | 1.021× | `healthy_odometer` |
| L5 | 0.436 | 0.279 | 1.041× | `healthy_odometer` |
| L6 | 0.408 | 0.277 | 1.116× | `healthy_odometer` |
| L7 | 0.423 | 0.281 | 1.070× | `healthy_odometer` |
| L8 | 0.409 | 0.277 | 1.139× | `healthy_odometer` |
| L9 | 0.387 | 0.280 | 1.131× | `healthy_odometer` |
| L10 | 0.372 | 0.274 | 1.181× | `healthy_odometer` |
| L11 | 0.379 | 0.273 | 1.102× | `healthy_odometer` |
