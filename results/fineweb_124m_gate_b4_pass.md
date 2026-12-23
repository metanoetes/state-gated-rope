# State-Gated RoPE — 12-Layer BPE Results (`mode=confirmatory_500m`)

- Total GPU/wall time: `158.6s` (estimated Modal H100 spend: **`$0.27`** / `$30.00` free credit)

## 1. Language Modeling Perplexity & Throughput

| Arm | Seed | Params | d_ff | Val Loss (nats) | Val PPL | tok_per_sec_T1024 | tok_per_sec_T4096 | eager_tok_per_sec_T1024 | eager_tok_per_sec_T4096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 0 | 123,587,328 | 3072 | 6.9147 | 1006.98 | 502,027 | 399,654 | 253,429 | 228,092 |
| `v2_spiral_62_2` | 0 | 123,587,760 | 2880 | 6.7969 | 895.03 | 442,577 | 359,920 | 211,854 | 194,059 |

## 2. Real-Prose Long-Context KV-Overwrite Accuracy

| Arm (Seed) | T1024_prose_overwritten_acc | T1024_prose_untouched_acc | T1024_boilerplate_overwritten_acc | T1024_boilerplate_untouched_acc | T2048_prose_overwritten_acc | T2048_prose_untouched_acc | T2048_boilerplate_overwritten_acc | T2048_boilerplate_untouched_acc | T4096_prose_overwritten_acc | T4096_prose_untouched_acc | T4096_boilerplate_overwritten_acc | T4096_boilerplate_untouched_acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` (s0) | 0.051 | 0.055 | 0.105 | 0.070 | 0.086 | 0.094 | 0.086 | 0.094 | 0.039 | 0.090 | 0.082 | 0.051 |
| `v2_spiral_62_2` (s0) | 0.051 | 0.051 | 0.078 | 0.066 | 0.086 | 0.090 | 0.086 | 0.094 | 0.043 | 0.094 | 0.098 | 0.062 |

### Overwritten-Key Stale-Memory Error Rate (Lower is Better)

| Arm (Seed) | T1024_prose_overwritten_stale_err | T1024_boilerplate_overwritten_stale_err | T2048_prose_overwritten_stale_err | T2048_boilerplate_overwritten_stale_err | T4096_prose_overwritten_stale_err | T4096_boilerplate_overwritten_stale_err |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` (s0) | 0.246 | 0.195 | 0.191 | 0.270 | 0.398 | 0.297 |
| `v2_spiral_62_2` (s0) | 0.250 | 0.234 | 0.176 | 0.238 | 0.395 | 0.312 |

## 3. 12-Layer Clock Odometer Diagnostics

### `v2_spiral_62_2` (seed=0) — Non-degenerate layers: `12/12` (`Gate B3 = PASS`)

| Layer | mean(g) | within_seq_std(g) | boundary_ratio | status |
|---:|---:|---:|---:|---|
| L0 | 0.512 | 0.159 | 0.972× | `healthy_odometer` |
| L1 | 0.393 | 0.264 | 1.051× | `healthy_odometer` |
| L2 | 0.448 | 0.291 | 1.175× | `healthy_odometer` |
| L3 | 0.394 | 0.275 | 1.214× | `healthy_odometer` |
| L4 | 0.424 | 0.281 | 1.122× | `healthy_odometer` |
| L5 | 0.382 | 0.256 | 1.168× | `healthy_odometer` |
| L6 | 0.370 | 0.264 | 1.126× | `healthy_odometer` |
| L7 | 0.365 | 0.267 | 1.151× | `healthy_odometer` |
| L8 | 0.389 | 0.274 | 1.112× | `healthy_odometer` |
| L9 | 0.420 | 0.276 | 1.101× | `healthy_odometer` |
| L10 | 0.382 | 0.275 | 1.134× | `healthy_odometer` |
| L11 | 0.367 | 0.261 | 1.199× | `healthy_odometer` |
