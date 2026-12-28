# Phase 1 Results — 1D Audio Codec LM (`124M`, `kyutai/mimi` RVQ-0, `mode=pilot`)

- **Estimated total Modal H100 spend:** **`$7.60`** (wall clock: `1546.9s` parallel across `5` arms)
- **Overall Pre-Registered Verdict (`PREREG_AUDIO_CODEC_124M.md`):** **`FAIL / PARTIAL`**

## 1. Gate G-B1 — In-Distribution MLS Test NLL (`T = 1024`) & Throughput

| Arm | Params | MLS Val NLL | MLS Test NLL ↓ | MLS Test PPL ↓ | Train tok/s | Long Inf tok/s | Cost USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `124,822,528` | `3.72301` | **`3.77365`** | `43.54` | `483,768` | `569,522` | `$1.28` |
| `cd_rope_causal` | `124,810,336` | `3.72493` | **`3.77862`** | `43.76` | `344,850` | `394,170` | `$1.82` |
| `fox_dekker_scalar` | `124,822,576` | `3.70151` | **`3.75526`** | `42.74` | `445,397` | `519,160` | `$1.40` |
| `helical_gqa_v21` | `124,822,708` | `3.70276` | **`3.75557`** | `42.76` | `428,927` | `499,667` | `$1.55` |
| `helical_gqa_v21_deadzone` | `124,822,756` | `3.69977` | **`3.75370`** | `42.68` | `432,621` | `500,594` | `$1.54` |

## 2. Gate G-B2 — Zero-Shot VoiceBank-DEMAND Speaking-Rate & Noisy-Pause Invariance

| Arm | `clean 1.0×` Tr-NLL | `0.5×` Tr-NLL (`Δ`) | `1.5×` Tr-NLL (`Δ`) | `noisy+2s` Tr-NLL (`Δ`) | Mean 3-Cond `Δ` ↓ | `0.5×` Vault Clock Ratio (`1.84×` frames) | `noisy+2s` Vault Clock Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `3.9437` | `3.8516` (`-0.0921`) | `5.4992` (`+1.5555`) | `4.5836` (`+0.6399`) | **`+0.7011`** | **`1.839×`** | `1.451×` |
| `cd_rope_causal` | `3.9620` | `3.8776` (`-0.0844`) | `5.5117` (`+1.5497`) | `4.5632` (`+0.6012`) | **`+0.6888`** | **`1.839×`** | `1.451×` |
| `fox_dekker_scalar` | `3.8651` | `3.6796` (`-0.1855`) | `5.3449` (`+1.4799`) | `4.3555` (`+0.4905`) | **`+0.5950`** | **`1.389×`** | `4.604×` |
| `helical_gqa_v21` | `3.7832` | `3.7321` (`-0.0511`) | `5.3570` (`+1.5738`) | `4.3175` (`+0.5343`) | **`+0.6857`** | **`1.587×`** | `1.157×` |
| `helical_gqa_v21_deadzone` | `3.7995` | `3.7408` (`-0.0587`) | `5.3715` (`+1.5720`) | `4.3442` (`+0.5447`) | **`+0.6860`** | **`1.553×`** | `1.082×` |

## 3. Gate G-B3a — Unprobed Single-Chapter Audiobook Extrapolation (`MLS test`)

| Arm | T1024 NLL (`Q4-Q1`) | T4096 NLL (`Q4-Q1`) | T8192 NLL (`Q4-Q1`) | T16384 NLL (`Q4-Q1`) |
|---|---:|---:|---:|---:|
| `standard_rope` | `3.7208` (`+0.018`) | `3.9249` (`+0.332`) | `4.0495` (`+0.408`) | `4.1951` (`+0.358`) |
| `cd_rope_causal` | `3.7262` (`+0.000`) | `3.9415` (`+0.328`) | `4.0604` (`+0.379`) | `4.2077` (`+0.339`) |
| `fox_dekker_scalar` | `3.7016` (`+0.012`) | `3.7407` (`+0.010`) | `3.7475` (`+0.008`) | `3.7772` (`-0.022`) |
| `helical_gqa_v21` | `3.6989` (`+0.013`) | `3.7418` (`+0.018`) | `3.7511` (`+0.019`) | `3.7830` (`-0.018`) |
| `helical_gqa_v21_deadzone` | `3.6980` (`+0.013`) | `3.7412` (`+0.017`) | `3.7502` (`+0.020`) | `3.7809` (`-0.017`) |

## 4. Gate G-B3b — 100%-Frozen-Clock Acoustic Recall (`overwritten` / `untouched`) & Zero-Probe Echo

| Arm | T1024 Over / Untouched | T4096 Over / Untouched | T8192 Over / Untouched | Echo T1024 `ΔNLL` / Top1 | Echo T4096 `ΔNLL` / Top1 | Echo T8192 `ΔNLL` / Top1 |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `0.094` / **`0.109`** | `0.062` / **`0.078`** | `0.094` / **`0.062`** | `-0.306` / `0.143` | `-0.412` / `0.156` | `-0.534` / `0.146` |
| `cd_rope_causal` | `0.188` / **`0.141`** | `0.062` / **`0.094`** | `0.172` / **`0.062`** | `-0.268` / `0.147` | `-0.384` / `0.157` | `-0.555` / `0.138` |
| `fox_dekker_scalar` | `0.188` / **`0.031`** | `0.125` / **`0.109`** | `0.156` / **`0.109`** | `-0.226` / `0.157` | `-0.087` / `0.194` | `-0.222` / `0.179` |
| `helical_gqa_v21` | `0.125` / **`0.078`** | `0.062` / **`0.125`** | `0.172` / **`0.078`** | `-0.267` / `0.147` | `-0.123` / `0.186` | `-0.219` / `0.168` |
| `helical_gqa_v21_deadzone` | `0.156` / **`0.094`** | `0.141` / **`0.125`** | `0.141` / **`0.031`** | `-0.272` / `0.152` | `-0.137` / `0.178` | `-0.247` / `0.174` |

## 5. Literal Kill-Gate Scorecard

```json
{
  "complete": true,
  "G_B1_id_nll": {
    "pass": false,
    "best_helical_nll": 3.7537,
    "gain_vs_standard_nats": 0.01995,
    "gain_vs_cd_rope_nats": 0.02492,
    "gain_vs_fox_nats": 0.00156
  },
  "G_B2a_ood_invariance": {
    "pass": false,
    "mean_3cond_delta_std": 0.70111,
    "mean_3cond_delta_cd": 0.68883,
    "mean_3cond_delta_helical_dz": 0.68602,
    "reduction_vs_std": 0.022,
    "reduction_vs_cd": 0.004,
    "abs_beats_both_all3": true
  },
  "G_B2b_rate_clock": {
    "pass": false,
    "helical_dz_vault_clock_ratio_05x": 1.553,
    "raw_frame_ratio_05x": 1.839
  },
  "G_B3a_extrapolation": {
    "pass": false,
    "horizon": "T16384",
    "best_helical_arm": "helical_gqa_v21_deadzone",
    "best_helical_nll": 3.7809,
    "best_helical_q4_minus_q1": -0.01721,
    "gain_vs_std_nats": 0.4142,
    "gain_vs_cd_nats": 0.4268
  },
  "G_B3b_early_recall": {
    "pass": false,
    "horizon": "T8192",
    "best_helical_untouched_acc": 0.0781,
    "fox_untouched_acc": 0.1094,
    "gap_vs_fox_pp": -3.13
  },
  "overall_pass": false
}
```
