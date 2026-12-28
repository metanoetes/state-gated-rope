# Phase 1 Results — 1D Audio Codec LM (`124M`, `kyutai/mimi` RVQ-0, `mode=7arm_closure`)

- **Estimated total Modal H100 spend:** **`$3.10`** (wall clock: `1362.3s` parallel across `7` arms)
- **Overall Pre-Registered Verdict (`PREREG_AUDIO_CODEC_124M.md`):** **`PASS`**

## 1. Gate G-B1 — In-Distribution MLS Test NLL (`T = 1024`) & Throughput

| Arm | Params | MLS Val NLL | MLS Test NLL ↓ | MLS Test PPL ↓ | Train tok/s | Long Inf tok/s | Cost USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `124,822,528` | `3.72301` | **`3.77365`** | `43.54` | `483,768` | `569,522` | `$1.28` |
| `cd_rope_causal` | `124,810,336` | `3.72493` | **`3.77862`** | `43.76` | `344,850` | `394,170` | `$1.82` |
| `fox_dekker_scalar` | `124,822,576` | `3.70151` | **`3.75526`** | `42.74` | `445,397` | `519,160` | `$1.40` |
| `helical_gqa_v21` | `124,822,708` | `3.70276` | **`3.75557`** | `42.76` | `428,927` | `499,667` | `$1.55` |
| `helical_gqa_v21_deadzone` | `124,822,756` | `3.69977` | **`3.75370`** | `42.68` | `432,621` | `500,594` | `$1.54` |
| `split_ema2_linear_audio` | `124,830,830` | `3.68292` | **`3.73706`** | `41.97` | `435,720` | `518,517` | `$1.46` |
| `decoupled_ema_rot_linear_forget` | `124,810,420` | `3.69080` | **`3.74371`** | `42.26` | `411,124` | `394,426` | `$1.60` |

## 2. Gate G-B2 — Zero-Shot VoiceBank-DEMAND Speaking-Rate & Noisy-Pause Invariance

| Arm | `clean 1.0×` Tr-NLL | `0.5×` Tr-NLL (`Δ`) | `1.5×` Tr-NLL (`Δ`) | `noisy+2s` Tr-NLL (`Δ`) | Mean 3-Cond `Δ` ↓ | `0.5×` Vault Clock Ratio (`1.84×` frames) | `noisy+2s` Vault Clock Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `3.9437` | `3.8516` (`-0.0921`) | `5.4992` (`+1.5555`) | `4.5836` (`+0.6399`) | **`+0.7011`** | **`1.839×`** | `1.451×` |
| `cd_rope_causal` | `3.9620` | `3.8776` (`-0.0844`) | `5.5117` (`+1.5497`) | `4.5632` (`+0.6012`) | **`+0.6888`** | **`1.839×`** | `1.451×` |
| `fox_dekker_scalar` | `3.8651` | `3.6796` (`-0.1855`) | `5.3449` (`+1.4799`) | `4.3555` (`+0.4905`) | **`+0.5950`** | **`1.389×`** | `4.604×` |
| `helical_gqa_v21` | `3.7832` | `3.7321` (`-0.0511`) | `5.3570` (`+1.5738`) | `4.3175` (`+0.5343`) | **`+0.6857`** | **`1.587×`** | `1.157×` |
| `helical_gqa_v21_deadzone` | `3.7995` | `3.7408` (`-0.0587`) | `5.3715` (`+1.5720`) | `4.3442` (`+0.5447`) | **`+0.6860`** | **`1.553×`** | `1.082×` |
| `split_ema2_linear_audio` | `3.7376` | `3.6114` (`-0.1262`) | `5.2806` (`+1.5430`) | `4.2649` (`+0.5273`) | **`+0.6480`** | **`1.479×`** | `1.009×` |
| `decoupled_ema_rot_linear_forget` | `3.7603` | `3.6305` (`-0.1298`) | `5.2827` (`+1.5223`) | `4.2808` (`+0.5204`) | **`+0.6377`** | **`1.644×`** | `1.130×` |

## 3. Gate G-B3a — Unprobed Single-Chapter Audiobook Extrapolation (`MLS test`)

| Arm | T1024 NLL (`Q4-Q1`) | T4096 NLL (`Q4-Q1`) | T8192 NLL (`Q4-Q1`) | T16384 NLL (`Q4-Q1`) |
|---|---:|---:|---:|---:|
| `standard_rope` | `3.7208` (`+0.018`) | `3.9249` (`+0.332`) | `4.0495` (`+0.408`) | `4.1951` (`+0.358`) |
| `cd_rope_causal` | `3.7262` (`+0.000`) | `3.9415` (`+0.328`) | `4.0604` (`+0.379`) | `4.2077` (`+0.339`) |
| `fox_dekker_scalar` | `3.7016` (`+0.012`) | `3.7407` (`+0.010`) | `3.7475` (`+0.008`) | `3.7772` (`-0.022`) |
| `helical_gqa_v21` | `3.6989` (`+0.013`) | `3.7418` (`+0.018`) | `3.7511` (`+0.019`) | `3.7830` (`-0.018`) |
| `helical_gqa_v21_deadzone` | `3.6980` (`+0.013`) | `3.7412` (`+0.017`) | `3.7502` (`+0.020`) | `3.7809` (`-0.017`) |
| `split_ema2_linear_audio` | `3.6868` (`+0.010`) | `3.7235` (`+0.009`) | `3.7323` (`+0.015`) | `3.7647` (`-0.018`) |
| `decoupled_ema_rot_linear_forget` | `3.6879` (`+0.014`) | `3.7314` (`+0.020`) | `3.7422` (`+0.021`) | `3.7740` (`-0.018`) |

## 4. Gate G-B3b — 100%-Frozen-Clock Acoustic Recall (`overwritten` / `untouched`) & Zero-Probe Echo

| Arm | T1024 Over / Untouched | T4096 Over / Untouched | T8192 Over / Untouched | Echo T1024 `ΔNLL` / Top1 | Echo T4096 `ΔNLL` / Top1 | Echo T8192 `ΔNLL` / Top1 |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `0.094` / **`0.109`** | `0.062` / **`0.078`** | `0.094` / **`0.062`** | `-0.306` / `0.143` | `-0.412` / `0.156` | `-0.534` / `0.146` |
| `cd_rope_causal` | `0.188` / **`0.141`** | `0.062` / **`0.094`** | `0.172` / **`0.062`** | `-0.268` / `0.147` | `-0.384` / `0.157` | `-0.555` / `0.138` |
| `fox_dekker_scalar` | `0.188` / **`0.031`** | `0.125` / **`0.109`** | `0.156` / **`0.109`** | `-0.226` / `0.157` | `-0.087` / `0.194` | `-0.222` / `0.179` |
| `helical_gqa_v21` | `0.125` / **`0.078`** | `0.062` / **`0.125`** | `0.172` / **`0.078`** | `-0.267` / `0.147` | `-0.123` / `0.186` | `-0.219` / `0.168` |
| `helical_gqa_v21_deadzone` | `0.156` / **`0.094`** | `0.141` / **`0.125`** | `0.141` / **`0.031`** | `-0.272` / `0.152` | `-0.137` / `0.178` | `-0.247` / `0.174` |
| `split_ema2_linear_audio` | — | — | — | `-0.290` / `0.148` | `-0.121` / `0.184` | `-0.252` / `0.170` |
| `decoupled_ema_rot_linear_forget` | — | — | — | `-0.258` / `0.161` | `-0.114` / `0.188` | `-0.217` / `0.169` |

## 4b. Zero-Probe Matched-Control Interleaved Speaker-Chapter Resumption (`Gain = Control - Treatment > 0`)

| Arm | T1024 Gain ± SE (Win%) | T4096 Gain ± SE (Win%) | T8192 Gain ± SE (Win%) |
|---|---:|---:|---:|
| `standard_rope` | **`+0.0252`** ± `0.0038` (`88%`) | **`+0.0115`** ± `0.0051` (`60%`) | **`+0.0083`** ± `0.0027` (`65%`) |
| `cd_rope_causal` | **`+0.0243`** ± `0.0041` (`90%`) | **`+0.0101`** ± `0.0036` (`65%`) | **`+0.0125`** ± `0.0041` (`67%`) |
| `fox_dekker_scalar` | **`+0.0225`** ± `0.0036` (`90%`) | **`+0.0050`** ± `0.0015` (`73%`) | **`+0.0024`** ± `0.0009` (`71%`) |
| `helical_gqa_v21` | **`+0.0124`** ± `0.0022` (`88%`) | **`+0.0002`** ± `0.0002` (`60%`) | **`-0.0001`** ± `0.0001` (`40%`) |
| `helical_gqa_v21_deadzone` | **`+0.0129`** ± `0.0027` (`81%`) | **`+0.0003`** ± `0.0002` (`60%`) | **`-0.0000`** ± `0.0001` (`48%`) |
| `split_ema2_linear_audio` | **`+0.0146`** ± `0.0026` (`83%`) | **`+0.0007`** ± `0.0002` (`65%`) | **`+0.0001`** ± `0.0001` (`54%`) |
| `decoupled_ema_rot_linear_forget` | **`+0.0130`** ± `0.0025` (`79%`) | **`+0.0008`** ± `0.0002` (`71%`) | **`+0.0002`** ± `0.0001` (`54%`) |

## 5. Literal Kill-Gate Scorecard

```json
{
  "complete": true,
  "best_closure_arm": "split_ema2_linear_audio",
  "per_arm": {
    "split_ema2_linear_audio": {
      "pass": true,
      "c1_id_nll_le_3.744": true,
      "test_nll": 3.73706,
      "gain_vs_std": 0.03659,
      "gain_vs_fox": 0.0182,
      "c2_ood_clean_and_noise": true,
      "vb_clean_1x_tr": 3.73758,
      "vb_noisy_onset": 3.9012,
      "fox_noisy_onset": 3.99228,
      "noisy_vault_clock_ratio": 1.009,
      "c3_mech_win": true,
      "max_nonvault_word_lift": 1.183,
      "vb_05x_tr": 3.61137,
      "t8192_speaker_resumption_gain": 9e-05,
      "fox_t8192_speaker_resumption_gain": 0.00242
    },
    "decoupled_ema_rot_linear_forget": {
      "pass": true,
      "c1_id_nll_le_3.744": true,
      "test_nll": 3.74371,
      "gain_vs_std": 0.02994,
      "gain_vs_fox": 0.01155,
      "c2_ood_clean_and_noise": true,
      "vb_clean_1x_tr": 3.76032,
      "vb_noisy_onset": 3.88665,
      "fox_noisy_onset": 3.99228,
      "noisy_vault_clock_ratio": 1.13,
      "c3_mech_win": true,
      "max_nonvault_word_lift": 14.307,
      "vb_05x_tr": 3.63051,
      "t8192_speaker_resumption_gain": 0.00018,
      "fox_t8192_speaker_resumption_gain": 0.00242
    }
  },
  "overall_pass": true
}
```
