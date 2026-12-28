# Audio Arm 8 Pre-Flight — `split_ema2_nope_vault_audio` (`hk=0` Strictly Unrotated NoPE)

- Params: `124,804,180` (`d_ff_mean=2313`, `layer_dffs=[2320, 2320, 2320, 2320, 2320, 2320, 2320, 2304, 2304, 2304, 2304, 2304]`)
- Cost: **`$1.50`** | Train: `429846 tok/s` | `16k` Inf: `451318 tok/s`
- MLS Val NLL: `3.69223` | **MLS Test NLL: `3.74587` (`PPL 42.35`)** (Arm 6 ref: `3.73706`)
- `16k` Single-Chapter NLL (raw / `+vault_mscale`): **`3.7709`** / **`3.7709`** (Arm 6 ref: `3.7647`)
- VoiceBank OOD Tr-NLL (`clean 1.0x / 0.5x / 1.5x / clean+2s / noisy+2s / onset`): `3.7511` / `3.6787` / `5.2913` / `3.7856` / `4.2679` (`3.9146`)
- **Matched-Control Speaker Resumption (raw):** `T1k=+0.0142` (`77%`), `T4k=+0.0043` (`71%`), **`T8k=+0.0020` (`77%`)** (Arm 6 ref: `+0.0001`, FoX ref: `+0.0024`, RoPE ref: `+0.0083`)
- **Matched-Control Speaker Resumption (`+vault_mscale`):** `T1k=+0.0142`, `T4k=+0.0046`, **`T8k=+0.0023`**
