# State-Gated RoPE — Reviewer-#2 Non-Scaling Closure Report (`124M` H100)

- Total H100 spend for full 5-objection closure: **`$1.76`**

## 1. 124M Component Attribution (`g_t == 1` Fixed Helix + V-Rotation vs. Stateful EMA Clock)

| Arm (`seed=0`, `123.59M` matched params, `500M` tok) | `d_ff` | Held-Out `FineWeb-Edu` Val Loss | Val PPL | `T=4096` Prose Over / Untouch | `T=4096` Boiler Over / Untouch |
|---|---:|---:|---:|---:|---:|
| `standard_rope` (`s0` ref) | 3072 | `3.4808` | `32.49` | `0.180 / 0.121` | `0.148 / 0.098` |
| `fixed_spiral_62_2` (`g_t == 1`, VO-RoPE + fixed helix) | 3072 | `3.4674` | `32.05` | `0.906 / 0.082` | `0.894 / 0.102` |
| **`v2_spiral_62_2`** (stateful EMA clock + V-rot + helix) | 2880 | **`3.4505`** | **`31.52`** | **`0.848 / 0.961`** | **`0.801 / 0.981`** |

## 2. Zero-Shot Downstream NLP (`LAMBADA` & `WikiText-103`, Pure Unprobed Checkpoints)

| Model (`seed=0`, unprobed `500M`-tok ckpt) | `LAMBADA` Acc (↑) | `LAMBADA` Target PPL (↓) | `WikiText-103` Test NLL (↓) | `WikiText-103` Test PPL (↓) |
|---|---:|---:|---:|---:|
| `standard_rope` | `0.1789` | `164.55` | `4.1277` | `62.04` |
| `fixed_spiral_62_2` | `0.1721` | `165.38` | `4.1245` | `61.84` |
| `v2_spiral_62_2` | `0.1834` | `137.98` | `4.0729` | `58.73` |

## 3. Zero-Shot Extrapolation vs. `Dynamic-NTK` & `YaRN` Across `4k`, `8k`, and `16k`

### Horizon `T4096` (`4×` Training Length, Unprobed Validation Stream Quarters `Q1 / Q2 / Q3 / Q4` Nats)

| Method | `Q1` | `Q2` | `Q3` | `Q4` | Single-Doc `Q1..Q4` (if >=4 docs) |
|---|---:|---:|---:|---:|---|
| `standard_rope_raw` | `3.4971` | `4.4854` | `5.6534` | `5.9236` | `3.493 / 4.392 / 5.363 / 5.633` |
| `standard_rope_dynamic_ntk` | `3.5468` | `3.5180` | `3.5225` | `4.5436` | `3.543 / 3.575 / 3.624 / 4.478` |
| `standard_rope_yarn` | `3.5566` | `3.5120` | `3.4615` | `3.4731` | `3.550 / 3.562 / 3.548 / 3.510` |
| `fixed_spiral_62_2` | `3.4867` | `3.4460` | `3.3953` | `3.4035` | `3.481 / 3.517 / 3.524 / 3.497` |
| `v2_spiral_62_2` | `3.4693` | `3.4202` | `3.3947` | `3.4140` | `3.460 / 3.478 / 3.490 / 3.466` |

### Horizon `T8192` (`8×` Training Length, Unprobed Validation Stream Quarters `Q1 / Q2 / Q3 / Q4` Nats)

| Method | `Q1` | `Q2` | `Q3` | `Q4` | Single-Doc `Q1..Q4` (if >=4 docs) |
|---|---:|---:|---:|---:|---|
| `standard_rope_raw` | `3.9720` | `5.8490` | `6.2250` | `6.4598` | `3.994 / 5.468 / 5.780 / 5.993` |
| `standard_rope_dynamic_ntk` | `3.6016` | `3.6366` | `4.3946` | `5.4728` | `3.702 / 3.720 / 4.304 / 5.195` |
| `standard_rope_yarn` | `3.5697` | `3.5554` | `3.5185` | `3.5309` | `3.668 / 3.636 / 3.602 / 3.652` |
| `fixed_spiral_62_2` | `3.4446` | `3.4245` | `3.3875` | `3.3978` | `3.555 / 3.550 / 3.546 / 3.549` |
| `v2_spiral_62_2` | `3.4215` | `3.4274` | `3.4115` | `3.4236` | `3.524 / 3.519 / 3.520 / 3.531` |

### Horizon `T16384` (`16×` Training Length, Unprobed Validation Stream Quarters `Q1 / Q2 / Q3 / Q4` Nats)

| Method | `Q1` | `Q2` | `Q3` | `Q4` | Single-Doc `Q1..Q4` (if >=4 docs) |
|---|---:|---:|---:|---:|---|
| `standard_rope_raw` | `4.8856` | `6.3507` | `6.6522` | `6.6709` | `4.750 / 5.865 / 6.117 / 6.212` |
| `standard_rope_dynamic_ntk` | `3.7678` | `4.1218` | `5.5274` | `5.8844` | `3.869 / 4.140 / 5.145 / 5.468` |
| `standard_rope_yarn` | `3.5877` | `3.6158` | `3.6229` | `3.5678` | `3.707 / 3.728 / 3.707 / 3.607` |
| `fixed_spiral_62_2` | `3.3954` | `3.3843` | `3.4308` | `3.3853` | `3.534 / 3.572 / 3.524 / 3.432` |
| `v2_spiral_62_2` | `3.3767` | `3.4069` | `3.4478` | `3.3910` | `3.491 / 3.534 / 3.497 / 3.397` |

## 4. Autoregressive `T = 1` KV-Cached Decode Speed & Prefix-Symmetry Checks

- **`B = 1` Decode Latency (`1024` prefill + `256` steps):** `standard_rope` `1239.1 tok/s` (`0.807 ms/step`) vs. `v2_spiral_62_2` `771.5 tok/s` (`1.296 ms/step`)
- **`B = 32` Decode Throughput (`1024` prefill + `256` steps):** `standard_rope` `24046.2 tok/s` vs. `v2_spiral_62_2` `17664.1 tok/s` (**`0.735×`**)
- **Exact KV-Cache Step Equivalence (`fp32` max `|Δ logit|`):** `2.29e-05`
- **Homogeneous Prefix `a^12` Without `<BOS>` Max Logit Spread:** `1.34e-05` (confirms exact Proposition 1 symmetry)
- **Homogeneous `a^12` After `<BOS>` Consecutive Step `|Δ logit|`:** `[1.5226, 2.7, 1.6353, 1.4102, 1.1566, 0.8398, 0.647, 0.5451, 0.5472, 0.5187, 0.4705]` (`<BOS>` breaks prefix symmetry)
