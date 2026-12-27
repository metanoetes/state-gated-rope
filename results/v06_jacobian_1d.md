# Paper 1 `v0.6.0` Real-1D Riemannian Jacobian & Physical KV-Eviction Results (`PREREG_V06_JACOBIAN_1D.md`)

> **Probe & Eviction Follow-Up Notice:** The frozen-clock `16k` KV probe rows in Section 2 below (`0.070 / 0.102`, `evict_acc 0.125 / 0.0625`) omitted `modal_decisive_closure`'s `T = 256 → 1024` curriculum and `0.5 LM` anchor (scoring chance `~8.3%` on both Naive and Jacobian) and are **superseded by [`results/v06_jacobian_1d_diag.md`](v06_jacobian_1d_diag.md)** (which also runs the unified `sink = 4` & scale-invariant relative-threshold X-ray on the exact same saved checkpoints). All pretraining, ID, code, `WT-103`, `LAMBADA`, `16k` LM, `VoiceBank`, speaker-resumption, and `sink = 1` pre-registered eviction metrics below are exact and untouched.

- **Wall Clock (2× H100 Parallel):** `1488.8s` | **Estimated Total H100 Spend:** **`$3.28`** (`Audio: $1.52`, `Text+Code 127M: $1.76`)

## 1. Speech Codec (`124.83M` `kyutai/mimi` RVQ-0 — Arm 9 `split_ema2_jacobian_audio` vs. Saved Arm 6 `β=0`)

- **Params:** `124,830,830` (`0` extra params) | **Train Speed:** `437,598 tok/s`
- **MLS Val / Test NLL:** `3.68354` / **`3.73769` (`PPL 42.00`)** (Arm 6 ref: `3.73706`, FoX: `3.75526`, RoPE: `3.77365`)
- **16k Single-Chapter NLL:** **`3.76353`** (Arm 6 ref: `3.7647`)
- **VoiceBank OOD:** `clean=3.7317`, `0.5x=3.6176`, `1.5x=5.2578`, `noisy+2s=4.2547` (onset `3.86085`, vault clock ratio **`0.975x`**)
- **Zero-Probe Speaker Resumption:** `T1k=+0.01390`, `T4k=+0.00066`, `T8k=+0.00034`

### Physical KV Eviction Audit (Audio `T = 16,384` Single Chapters & `VoiceBank noisy+2s`)

| Eval Split & Model | `τ` | Dense NLL | Evict NLL (`ΔNLL`↓) | Mean Max Logit Shift↓ | Mem KV Evicted | Total KV Evicted |
|---|---:|---:|---:|---:|---:|---:|
| 16k Chapters — **Arm 9 Jacobian (`β=1`)** | `tau_0.02` | `3.7537` | `3.7537` (`+0.0000`) | **`0.1535`** | `12.0%` | `33.8%` |
| 16k Chapters — Arm 6 Naive (`β=0`) | `tau_0.02` | `3.7533` | `3.7542` (`+0.0009`) | `0.1594` | `8.2%` | `30.9%` |
| 16k Chapters — **Arm 9 Jacobian (`β=1`)** | `tau_0.05` | `3.7537` | `3.7543` (`+0.0006`) | `0.2365` | `19.4%` | `39.3%` |
| 16k Chapters — Arm 6 Naive (`β=0`) | `tau_0.05` | `3.7533` | `3.7547` (`+0.0014`) | **`0.2324`** | `14.6%` | `35.7%` |
| 16k Chapters — **Arm 9 Jacobian (`β=1`)** | `tau_0.1` | `3.7537` | `3.7593` (`+0.0056`) | `0.4913` | `27.4%` | `45.3%` |
| 16k Chapters — Arm 6 Naive (`β=0`) | `tau_0.1` | `3.7533` | `3.7561` (`+0.0028`) | **`0.3727`** | `23.4%` | `42.3%` |
| 16k Chapters — Arm 6 Equal-KV Sink+Win (`W=6105`) | `match` | `3.7533` | `3.7529` (`-0.0004`) | — | — | `39.3%` |
| 16k Chapters — RoPE Equal-KV Sink+Win (`W=6105`) | `match` | — | `4.1171` | — | — | `39.3%` |
| VB noisy+2s — **Arm 9 Jacobian (`β=1`)** | `tau_0.02` | `4.2547` | `4.2482` (`-0.0065`) | **`0.1947`** | `13.8%` | `29.6%` |
| VB noisy+2s — Arm 6 Naive (`β=0`) | `tau_0.02` | `4.2650` | `4.2635` (`-0.0015`) | `0.2059` | `10.9%` | `27.4%` |
| VB noisy+2s — **Arm 9 Jacobian (`β=1`)** | `tau_0.05` | `4.2547` | `4.2510` (`-0.0037`) | `0.3256` | `19.8%` | `34.1%` |
| VB noisy+2s — Arm 6 Naive (`β=0`) | `tau_0.05` | `4.2650` | `4.2651` (`+0.0001`) | **`0.2838`** | `16.7%` | `31.7%` |
| VB noisy+2s — **Arm 9 Jacobian (`β=1`)** | `tau_0.1` | `4.2547` | `4.2434` (`-0.0113`) | `0.4324` | `26.5%` | `39.1%` |
| VB noisy+2s — Arm 6 Naive (`β=0`) | `tau_0.1` | `4.2650` | `4.2646` (`-0.0004`) | **`0.3808`** | `24.1%` | `37.3%` |
| VB noisy+2s — Arm 6 Equal-KV Sink+Win (`W=26`) | `match` | `4.2650` | `4.2645` (`-0.0006`) | — | — | `34.2%` |
| VB noisy+2s — RoPE Equal-KV Sink+Win (`W=26`) | `match` | — | `4.5795` | — | — | `34.2%` |

## 2. Text+Code `127M` `85/15` GQA (`split_ema2_jacobian_gqa` vs. Saved `split_ema2_linear_gqa` `β=0`)

- **Params:** `127,018,062` (`0` extra params) | **Train Speed:** `484,501 tok/s`
- **Combined `85/15` NLL:** **`3.3702`** (Naive ref: `3.3729`, RoPE: `3.4087`)
- **`5M` FineWeb NLL:** `3.6545` (`PPL 38.65`) | **Python All:** `1.7594` (`PPL 5.81`) | **Python `>=8 / >=12`-Indent:** `3.0470 / 3.1432` (Naive ref: `3.066 / 3.151`, RoPE: `3.134 / 3.251`)
- **`WT-103` PPL:** `75.196` (Naive ref: `74.26`) | **`LAMBADA` Acc / PPL:** `0.1653` / `233.038` (Naive ref: `0.1488 / 238.8`)
- **`n=64` `16k` Single-Doc `Q4` (raw / `+vm`):** **`3.6113` / `3.6047`** (Naive ref: `3.599 / 3.590`, RoPE: `6.091`)
- **Frozen-Clock `16k` Prose Over/Unt:** `0.070 / 0.102` | **Boiler Over/Unt:** `0.086 / 0.070`

### Physical KV Eviction Audit (`n=64` Contiguous `16k` Single Docs)

| Model | `τ` | Dense NLL | Evict NLL (`ΔNLL`↓) | Mean Max Logit Shift↓ | Mem KV Evicted | Total KV Evicted |
|---|---:|---:|---:|---:|---:|---:|
| **127M Jacobian (`β=1`)** | `tau_0.02` | `3.6488` | `3.8703` (`+0.2215`) | `1.9198` | `24.6%` | `43.2%` |
| 127M Naive (`β=0`) | `tau_0.02` | `3.6379` | `3.7420` (`+0.1040`) | **`1.4397`** | `19.9%` | `39.7%` |
| **127M Jacobian (`β=1`)** | `tau_0.05` | `3.6488` | `3.9133` (`+0.2646`) | `2.2059` | `35.0%` | `51.1%` |
| 127M Naive (`β=0`) | `tau_0.05` | `3.6379` | `3.8543` (`+0.2163`) | **`2.0473`** | `32.7%` | `49.3%` |
| **127M Jacobian (`β=1`)** | `tau_0.1` | `3.6488` | `3.9564` (`+0.3077`) | **`2.4639`** | `43.3%` | `57.3%` |
| 127M Naive (`β=0`) | `tau_0.1` | `3.6379` | `3.9390` (`+0.3011`) | `2.4751` | `42.0%` | `56.3%` |
| **127M Jacobian (`β=1`, mem-only `W_rul=∞`)** | `tau_0.05` | `3.7166` | `3.9756` (`+0.2589`) | `2.1987` | `33.9%` | `25.4%` |
| 127M Naive (`β=0`, mem-only `W_rul=∞`) | `tau_0.05` | `3.7019` | `3.9071` (`+0.2052`) | **`1.9915`** | `31.5%` | `23.7%` |
| 127M Naive Equal-KV Sink+Win (`W=4671`) | `match` | `3.6379` | `3.6311` (`-0.0068`) | — | — | `51.1%` |
| 127M RoPE Equal-KV Sink+Win (`W=4671`) | `match` | — | `5.7031` | — | — | `51.1%` |

### Evicted `16k` Boilerplate Recall (`τ = 0.05`)
- **127M Jacobian (`β=1`):** `{"tau_0.05": {"T16384_boilerplate_overwritten_evict_acc": 0.125, "T16384_boilerplate_overwritten_max_logit_shift": 0.28168, "T16384_boilerplate_overwritten_kv_evicted_pct_mem": 69.85, "T16384_boilerplate_overwritten_kv_evicted_pct_tot": 77.19, "T16384_boilerplate_untouched_evict_acc": 0.0625, "T16384_boilerplate_untouched_max_logit_shift": 0.29388, "T16384_boilerplate_untouched_kv_evicted_pct_mem": 69.96, "T16384_boilerplate_untouched_kv_evicted_pct_tot": 77.27}}`
- **127M Naive (`β=0`):** `{"tau_0.05": {"T16384_boilerplate_overwritten_evict_acc": 0.0625, "T16384_boilerplate_overwritten_max_logit_shift": 0.0625, "T16384_boilerplate_overwritten_kv_evicted_pct_mem": 45.24, "T16384_boilerplate_overwritten_kv_evicted_pct_tot": 58.73, "T16384_boilerplate_untouched_evict_acc": 0.1562, "T16384_boilerplate_untouched_max_logit_shift": 0.0625, "T16384_boilerplate_untouched_kv_evicted_pct_mem": 45.23, "T16384_boilerplate_untouched_kv_evicted_pct_tot": 58.73}}` (Dense: `{"T1024_prose_overwritten_acc": 0.0938, "T1024_prose_untouched_acc": 0.0625, "T1024_boilerplate_overwritten_acc": 0.0781, "T1024_boilerplate_untouched_acc": 0.1016, "T16384_prose_overwritten_acc": 0.0703, "T16384_prose_untouched_acc": 0.1172, "T16384_boilerplate_overwritten_acc": 0.0547, "T16384_boilerplate_untouched_acc": 0.1406}`)
