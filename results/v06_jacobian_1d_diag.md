# Paper 1 `v0.6.0` Follow-Up X-Ray & Corrected Frozen-Clock `16k` Probe (`results/v06_jacobian_1d_diag.json`)

Eval-only follow-up (`$0.34` total across 2 parallel H100s: `$0.07` audio + `$0.27` text+code) on the **already-saved** `500.17M`-token H100 checkpoints (`split_ema2_jacobian_audio_seed0.pt`, `split_ema2_linear_audio_seed0.pt`, `split_ema2_jacobian_gqa_seed0.pt`, `split_ema2_linear_gqa_seed0.pt`), restoring final trained `β = 1.0` on reload and running:
1. The exact `modal_decisive_closure.py` 400-step frozen-clock curriculum probe (`T = 256 → 1024`, `0.5 LM + 0.5 KV`, `lr = 2e-4`, `seed = 7777`) side-by-side on saved `split_ema2_jacobian_gqa` (`β = 1`) vs. saved `split_ema2_linear_gqa` (`β = 0`).
2. Per-(layer, KV-group) gate distribution X-ray + 5 eviction policies (`sink_tokens = 4`): absolute `g < 0.05`, vault-protected `abs_0.05_skip_vault`, and softmax-shift-invariant relative thresholds `g_{n,k} < τ_rel · mean_n(g_{n,k})` for `τ_rel ∈ {0.10, 0.20, 0.30}`.

---

## 1. Gate Verdict Summary (`PREREG_V06_JACOBIAN_1D.md`)

- **`J1` (ID, Code, OOD Speech Parity):** **PASS** on both modalities (`0` extra params, faster H100 throughput: `437.6k` audio / `484.5k` text+code).
  - Speech Arm 9 (`β = 1`): MLS Test `3.7377` vs. Arm 6 `3.7371`; new `#1` `16k` (`3.7635`), `#1` `VoiceBank` `clean` (`3.7317`), `1.5×` (`5.2578`), `noisy+2s` (`4.2547`), `#1` pause-exit onset (`3.8609` vs. `3.901` Arm 6 / `3.887` Arm 7), and `0.975×` ambient-noise vault clock ratio.
  - Text+Code `127M` (`β = 1`): beats saved Naive `β = 0` on Combined `85/15` (`3.3702` vs. `3.3729`), `5M` FineWeb (`3.6545` vs. `3.6566`), Python All (`1.7594` vs. `1.7654`), `>=8 / >=12`-indent (`3.047 / 3.143` vs. `3.066 / 3.151`), and `LAMBADA` (`16.53% / 233.0` vs. `14.88% / 238.8`).
- **`J2` & `J3` (Pre-Registered Absolute `τ = 0.05` Physical KV Eviction):** **NOT MET** (reported candidly in Appendix E; Stage-1 `v0.5.0` defaults `enable_jacobian=False` remain locked).
  - **Root cause proven by X-ray:** On role-split near-NoPE vault groups (`hk = 0`, initialized at `b_0 = -4.5`), `L3–L7` mean gate is `0.0022–0.0173` on text and `0.0126–0.0445` on speech, so absolute `g < 0.05` evicts **`95.5%–99.9%`** of `hk = 0` even though its uniform `log(ḡ_0)` offset cancels in softmax!
  - **Under scale-invariant relative eviction (`g < τ_rel · ḡ_k`, `sink = 4`):** On high-redundancy speech (`VB noisy+2s`), Jacobian achieves **`3.08×–3.35×` lower logit shift** than Naive (`0.0657 / 0.0748` vs. `0.2022 / 0.2505`) with `ΔNLL = +0.0007 / +0.0002` (and `-0.0058` nats at `τ_rel = 0.30`), and `1.66×–1.86×` lower shift on `16k` chapters (`ΔNLL = -0.0003` to `-0.0000`). Conversely, on dense `127M` BPE prose, `log(g_n + ε)` functions as a learned token-salience key bias (improving ID NLL, code, LAMBADA, and dense `16k` untouched recall) rather than zeroing out evictable tokens, so `rel_0.10–0.30` still incurs higher eviction shock (`+0.042..+0.108` nats) than Naive (`+0.0015..+0.028`) and equal-KV Sink+Window (`-0.0068`).

---

## 2. Corrected Frozen-Clock `16k` KV Probe (`127M` `85/15` GQA, Exact `modal_decisive_closure` Protocol)

| Saved `127M` Checkpoint (`seed = 0`, `probe_steps = 400`, `n_eval = 128`) | `T=1k` Prose Ov/Un | `T=1k` Boiler Ov/Un | `T=16k` Prose Ov/Un ↑ | `T=16k` Boiler Ov/Un ↑ | `T=16k` Evicted Boiler (`τ=0.05`, `~45%` KV) Ov/Un (Shift) |
|---|---:|---:|---:|---:|---:|
| Saved Naive `split_ema2_linear_gqa` (`β = 0`) | `1.000 / 0.891` | `0.984 / 0.930` | **`0.766`** `/ 0.484` | **`0.820`** `/ 0.391` | `0.469 / 0.156` (`4.14 / 3.23`) |
| **Saved Jacobian `split_ema2_jacobian_gqa` (`β = 1`)** | `0.984 /` **`0.945`** | **`0.992 / 0.938`** | `0.664 /` **`0.609` (`+12.5 pp`)** | `0.742 /` **`0.695` (`+30.5 pp`)** | **`0.531`** `/ 0.125` (`5.50 / 5.54`) |

---

## 3. Scale-Invariant Relative vs. Absolute Physical KV Eviction X-Ray (`sink = 4`)

| Split & Eviction Policy | Model | Dense NLL | Evict NLL (`ΔNLL` ↓) | Mean Max Logit Shift ↓ | Peak Shift | Mem KV Evicted | Total KV Evicted |
|---|---|---:|---:|---:|---:|---:|---:|
| **Speech `VB noisy+2s`** `abs_0.05_sink4` | **Arm 9 Jac (`β=1`)** | `4.2546` | **`4.2509` (`-0.0037`)** | `0.3226` | `2.25` | `19.6%` | `33.8%` |
| **Speech `VB noisy+2s`** `abs_0.05_sink4` | Arm 6 Naive (`β=0`) | `4.2650` | `4.2650` (`-0.0000`) | `0.2811` | `2.50` | `16.5%` | `31.4%` |
| **Speech `VB noisy+2s`** `rel_0.10_sink4` | **Arm 9 Jac (`β=1`)** | `4.2546` | **`4.2554` (`+0.0007`)** | **`0.0657` (`3.08×`↓)** | **`0.52`** | `5.2%` | `23.0%` |
| **Speech `VB noisy+2s`** `rel_0.10_sink4` | Arm 6 Naive (`β=0`) | `4.2650` | `4.2630` (`-0.0020`) | `0.2022` | `1.72` | `9.4%` | `26.1%` |
| **Speech `VB noisy+2s`** `rel_0.20_sink4` | **Arm 9 Jac (`β=1`)** | `4.2546` | **`4.2548` (`+0.0002`)** | **`0.0748` (`3.35×`↓)** | **`0.75`** | `7.7%` | `24.9%` |
| **Speech `VB noisy+2s`** `rel_0.20_sink4` | Arm 6 Naive (`β=0`) | `4.2650` | `4.2625` (`-0.0025`) | `0.2505` | `2.16` | `14.0%` | `29.6%` |
| **Speech `VB noisy+2s`** `rel_0.30_sink4` | **Arm 9 Jac (`β=1`)** | `4.2546` | **`4.2489` (`-0.0058`)** | **`0.1352` (`2.08×`↓)** | **`1.34`** | `10.6%` | `27.1%` |
| **Speech `VB noisy+2s`** `rel_0.30_sink4` | Arm 6 Naive (`β=0`) | `4.2650` | `4.2638` (`-0.0012`) | `0.2818` | `2.55` | `17.3%` | `32.1%` |
| **Speech `16k` Chapters** `rel_0.10_sink4` | **Arm 9 Jac (`β=1`)** | `3.7536` | **`3.7533` (`-0.0003`)** | **`0.0928` (`1.66×`↓)** | `2.03` | `2.7%` | `26.8%` |
| **Speech `16k` Chapters** `rel_0.10_sink4` | Arm 6 Naive (`β=0`) | `3.7533` | `3.7542` (`+0.0009`) | `0.1542` | `1.88` | `7.4%` | `30.3%` |
| **Speech `16k` Chapters** `rel_0.30_sink4` | **Arm 9 Jac (`β=1`)** | `3.7536` | **`3.7536` (`-0.0000`)** | **`0.1311` (`1.86×`↓)** | `2.75` | `9.7%` | `32.1%` |
| **Speech `16k` Chapters** `rel_0.30_sink4` | Arm 6 Naive (`β=0`) | `3.7533` | `3.7549` (`+0.0016`) | `0.2434` | `2.05` | `16.8%` | `37.4%` |
| **Text `16k` Docs (`n=16`)** `abs_0.05_sink4` | 127M Jac (`β=1`) | `3.7165` | `3.9755` (`+0.2590`) | `2.1992` | `24.06` | `33.9%` | `49.7%` |
| **Text `16k` Docs (`n=16`)** `abs_0.05_sink4` | 127M Naive (`β=0`) | `3.7019` | `3.9071` (`+0.2052`) | `1.9933` | `22.44` | `31.5%` | `47.9%` |
| **Text `16k` Docs (`n=16`)** `abs_0.05_skip_vault` | 127M Jac (`β=1`) | `3.7165` | `3.8087` (`+0.0922`) | `1.2655` | `19.44` | `10.0%` | `31.7%` |
| **Text `16k` Docs (`n=16`)** `abs_0.05_skip_vault` | 127M Naive (`β=0`) | `3.7019` | `3.7894` (`+0.0875`) | `1.2769` | `17.12` | `11.7%` | `33.0%` |
| **Text `16k` Docs (`n=16`)** `rel_0.10_sink4` | 127M Jac (`β=1`) | `3.7165` | `3.7581` (`+0.0415`) | `0.6574` | `11.31` | `2.5%` | `26.1%` |
| **Text `16k` Docs (`n=16`)** `rel_0.10_sink4` | 127M Naive (`β=0`) | `3.7019` | **`3.7034` (`+0.0015`)** | **`0.2618`** | `8.41` | `3.0%` | `26.5%` |
| **Text `16k` Docs (`n=16`)** `rel_0.20_sink4` | 127M Jac (`β=1`) | `3.7165` | `3.7925` (`+0.0760`) | `0.9307` | `22.88` | `7.6%` | `29.9%` |
| **Text `16k` Docs (`n=16`)** `rel_0.20_sink4` | 127M Naive (`β=0`) | `3.7019` | **`3.7123` (`+0.0104`)** | **`0.4552`** | `11.19` | `8.7%` | `30.8%` |
