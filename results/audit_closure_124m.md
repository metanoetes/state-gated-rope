# State-Gated RoPE — Full Audit Closure Report (`124M` H100)

- Total H100 spend: **`$5.17`** (`code_shard`: `iamtarun/python_code_instructions_18k_alpaca:train`)

## 1. 3 New 500M-Token 124M Runs (Dekker Double-`bf16` `60+4`, `0` Dead Weights, Zero `8000` Clamp)

| Arm (`s0`, `500M` tok) | Params | `d_ff` | Val Loss (`1.31M`) | `T=1024` tok/s | `T=4096` tok/s | `T=4096` Prose Over / Untouch | `T=4096` Boiler Over / Untouch |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v2_spiral_dekker_60_4` | `123,587,760` | `2928` | `3.4524` | `432,050` | `353,181` | `0.875 / 0.930` | `0.820 / 0.906` |
| `unary_spiral_dekker_60_4` | `123,587,616` | `3114` | `3.4489` | `455,165` | `372,084` | `0.965 / 0.961` | `0.891 / 0.973` |
| `fox_dekker_scalar` | `123,587,472` | `3114` | `3.4698` | `472,518` | `386,793` | `0.984 / 0.602` | `0.973 / 0.598` |

## 2. Unified 6-Checkpoint Audit (Full `5.0M` FineWeb, `2.0M` Python Code & Indentation, `LAMBADA`, `WikiText-103`)

| Model (`s0` unprobed) | Full `5M` FineWeb NLL (PPL) | `WikiText-103` NLL (PPL) | `LAMBADA` Acc (PPL) | Python Code NLL (PPL) | After `>=8`-Space Indent NLL | After `>=4` Repeat-Tok NLL | `bf16` KV Top-1 Agree |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `3.4868` (`32.68`) | `4.1277` (`62.04`) | `0.1789` (`164.5`) | `3.3151` (`27.52`) | `0.0000` | `1.7118` | `0.9922` |
| `fox_dekker_scalar` | `3.4746` (`32.29`) | `4.1194` (`61.52`) | `0.1725` (`161.3`) | `3.3204` (`27.67`) | `0.0000` | `1.6169` | `0.9688` |
| `fixed_spiral_62_2` | `3.4723` (`32.21`) | `4.1245` (`61.84`) | `0.1721` (`165.4`) | `3.2897` (`26.84`) | `0.0000` | `1.6657` | `0.9922` |
| `unary_spiral_dekker_60_4` | `3.4544` (`31.64`) | `4.0792` (`59.10`) | `0.1828` (`141.3`) | `3.2859` (`26.73`) | `0.0000` | `1.6034` | `1.0000` |
| `v2_spiral_62_2` | `3.4561` (`31.69`) | `4.0729` (`58.73`) | `0.1834` (`138.0`) | `3.3058` (`27.27`) | `0.0000` | `1.6805` | `0.9922` |
| `v2_spiral_dekker_60_4` | `3.4577` (`31.74`) | `4.0882` (`59.63`) | `0.1880` (`138.9`) | `3.3860` (`29.55`) | `0.0000` | `1.7787` | `1.0000` |

*(Note: In GPT-2 `tiktoken`, multi-space Python indentation tokenizes as consecutive single-space tokens `tid = 220`, so indentation runs are captured directly by the `After >=4 Repeat-Tok NLL` stratum across `n = 299,731` positions out of `1,843,200` Python tokens.)*

## 3. Zero-Shot `4k`, `8k`, `16k` Extrapolation vs. True Per-Position `Dynamic-YaRN` & `Dynamic-NTK`

### `T4096` (`4×` $T_{\text{train}}$)

| Method | Stream `Q1` | Stream `Q2` | Stream `Q3` | Stream `Q4` | Contiguous Single-Doc `Q1..Q4` |
|---|---:|---:|---:|---:|---|
| `standard_rope_true_dynamic_ntk` | `3.4970` | `3.6498` | `4.3000` | `5.0086` | `3.493 / 3.701 / 4.314 / 4.860` |
| `standard_rope_true_dynamic_yarn` | `3.4971` | `3.9280` | `4.3004` | `4.5110` | `3.493 / 3.911 / 4.218 / 4.348` |
| `fox_dekker_scalar` | `3.4886` | `3.4360` | `3.3828` | `3.3916` | `3.479 / 3.497 / 3.489 / 3.459` |
| `unary_spiral_dekker_60_4` | `3.4652` | `3.4154` | `3.3672` | `3.3817` | `3.459 / 3.474 / 3.464 / 3.429` |
| `v2_spiral_dekker_60_4` | `3.4718` | `3.4179` | `3.3783` | `3.3998` | `3.457 / 3.479 / 3.479 / 3.453` |

### `T8192` (`8×` $T_{\text{train}}$)

| Method | Stream `Q1` | Stream `Q2` | Stream `Q3` | Stream `Q4` | Contiguous Single-Doc `Q1..Q4` |
|---|---:|---:|---:|---:|---|
| `standard_rope_true_dynamic_ntk` | `3.5557` | `4.7088` | `5.3468` | `5.5234` | `3.650 / 4.576 / 5.068 / 5.239` |
| `standard_rope_true_dynamic_yarn` | `3.6981` | `4.4567` | `4.7098` | `4.8667` | `3.755 / 4.295 / 4.440 / 4.597` |
| `fox_dekker_scalar` | `3.4394` | `3.4126` | `3.3723` | `3.3759` | `3.545 / 3.513 / 3.491 / 3.504` |
| `unary_spiral_dekker_60_4` | `3.4199` | `3.3960` | `3.3832` | `3.4024` | `3.522 / 3.488 / 3.467 / 3.485` |
| `v2_spiral_dekker_60_4` | `3.4207` | `3.4145` | `3.3917` | `3.4079` | `3.525 / 3.504 / 3.496 / 3.515` |

### `T16384` (`16×` $T_{\text{train}}$)

| Method | Stream `Q1` | Stream `Q2` | Stream `Q3` | Stream `Q4` | Contiguous Single-Doc `Q1..Q4` |
|---|---:|---:|---:|---:|---|
| `standard_rope_true_dynamic_ntk` | `4.0761` | `5.4625` | `5.7373` | `5.8646` | `4.095 / 5.116 / 5.316 / 5.413` |
| `standard_rope_true_dynamic_yarn` | `4.0228` | `4.8166` | `5.0450` | `5.1085` | `3.998 / 4.507 / 4.625 / 4.642` |
| `fox_dekker_scalar` | `3.3785` | `3.3665` | `3.3870` | `3.3184` | `3.498 / 3.495 / 3.436 / 3.326` |
| `unary_spiral_dekker_60_4` | `3.3613` | `3.3779` | `3.4345` | `3.3701` | `3.472 / 3.477 / 3.450 / 3.370` |
| `v2_spiral_dekker_60_4` | `3.3725` | `3.3903` | `3.4350` | `3.3667` | `3.490 / 3.518 / 3.482 / 3.380` |
