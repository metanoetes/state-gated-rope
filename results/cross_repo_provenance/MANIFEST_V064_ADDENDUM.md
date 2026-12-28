# Artifact Provenance Addendum (`v0.6.4`): Unadapted `16k` Prefix Utilization, Live H100 FA3 2-ch vs. 4-ch Dekker Audit, Static-Hetero Control (`B2`), & Adaptive No-V-Rot Ablation (`B3-min`)

- **Date:** `2026-12-28`
- **Parent Frozen Manifests:** [`MANIFEST.md`](MANIFEST.md) & [`MANIFEST_V063_ADDENDUM.md`](MANIFEST_V063_ADDENDUM.md) *(both untouched per Gate 1 `origin/main` integrity)*
- **Runner:** [`../../modal_v064_closure.py`](../../modal_v064_closure.py) (Modal apps `ap-GcIU5VGuFlLm8zk9HoPRh7` for Job 1 `B1`, `ap-1KwCEjQD6Yg2UWPU8dN8xM` detached for fixed `B1b`, `B2`, and `B3-min`; total completed H100 spend `~$3.45`)

---

## 1. New Archived Raw JSON Artifacts (`v0.6.4`)

| Audit / Control | Raw JSON | Hardware / Spend | Key Result |
|---|---|---|---|
| **B1a: Zero-Adaptation `16k` Distant-Prefix Utilization (`n = 64` docs, identical `1k` local prefix)** | [`../v064_prefix_utilization_16k.json`](../v064_prefix_utilization_16k.json) | `NVIDIA H100 80GB HBM3` (`109.6s`, `$0.131` incl. initial `B1b`) | Evaluates `19` unprobed `124M` checkpoint configurations across `65,536` target tokens (`10,864` rare distant-only repeats, `13,002` distant-only bigrams). Constant-clock `fixed_spiral_62_2` is virtually blind past `1k` (`+0.0001` all / `+0.0014` rare / `+0.0020` bigram); `split_ema2_rolesplit_60_4` (`3/3` seeds) reads distant context (`+0.0315` all / `+0.1110` rare / `+0.1136` bigram, $p < 10^{-16}$); and **`split_ema2_rolesplit_qk_60_4` (V-rot OFF)** reaches **`+0.0591` all / `+0.1508` (`+0.1674` `+vm`) rare / `+0.1634` (`+0.1790` `+vm`) bigram**, beating `2k` truncation zero-shot (`+0.0555` / `+0.0777` nats). |
| **B1b/B1c: Live H100 `FLASH_ATTENTION` 2-ch Key-Only vs. 4-ch Centered Dekker + QK-Only Triton Parity** | [`../v064_dekker_2ch_vs_4ch_h100.json`](../v064_dekker_2ch_vs_4ch_h100.json) | `NVIDIA H100 80GB HBM3` (`4.7s`, `$0.006` fixed-`dC` rerun) | `2/2` QK-only Dekker Triton parity checks pass (`fp32` `rel_l2 ≤ 1e-7`, `bf16` `≤ 1.8e-3`). In live H100 `FLASH_ATTENTION` (`D=128`), 2-ch key-only Dekker matches 4-ch centered Dekker up to $\lambda C_T \le 25\text{k}$ (`64k` tail `rel_l2 = 0.02605` vs. `0.02603` vs. `0.945` single-`bf16`; `13.67` vs. `13.48 ms` fwd), while 4-ch centering stabilizes `dC` backward via diagonal bias cancellation past $\lambda C_T \ge 50\text{k}$ (`0.068` vs. `0.182` at `50k`; `0.144` vs. `0.723` at `100k`; `0.957` vs. `4.2e4` at `250k`). |
| **B2: Speed-Matched Static Heterogeneous Clock (`static_hetero_dekker_60_4`, `s0`, `500M` tok)** | [`../v064_b2_static_hetero_124m.json`](../v064_b2_static_hetero_124m.json) | `NVIDIA H100 80GB HBM3` (`1,126.3s` train, `1,309.7s` total, `$1.564`) | Non-trainable `12×12` per-head constant speeds copied from `split_ema2_rolesplit_60_4 s0` (`min=0.0036, med=0.3913, max=0.9874`), `123,587,472` params (`d_ff=3120`), `477.8k tok/s` (`0.962×` RoPE). Captures `~85%` of short-context ID NLL win (`3.4499` `1.31M`, `3.4550` `5M`, `59.59` WT-103, `142.1` LAMBADA, `#1` `24.44` Python PPL) yet collapses on `16k` untouched recall (`16.4% / 16.4%`) and lags on `16k` doc `Q4` (`3.586 / 3.533`). |
| **B3-min: Matched Adaptive Role-Split Without Value Rotation (`split_ema2_rolesplit_qk_60_4`, `s0`, `500M` tok)** | [`../v064_b3min_rolesplit_qk_124m.json`](../v064_b3min_rolesplit_qk_124m.json) | `NVIDIA H100 80GB HBM3` (`1,205.7s` train, `1,467.3s` total, `$1.753`) | Exact `split_ema2_rolesplit_60_4` (`123,569,226` params, `d_ff=3082`, bit-identical step-0 weights) with V-rotation OFF (`453.9k tok/s`). Trades `+0.0059` nats `5M` FW (`3.4562` vs. `3.4503`) for `#1` `LAMBADA` (`18.82% / 136.6`), `#1` role-split `16k` doc `Q4` (`3.468 / 3.451`), `1.89×` higher unadapted `16k` prefix utilization, and `#1` streaming `16k` frozen-clock recall (**`90.6% / 87.5%` prose, `93.0% / 90.6%` boilerplate**). |

---

## 2. New Persisted Modal Volume Checkpoints (`state-gated-rope-fineweb-cache/checkpoints/`)

| Checkpoint | Bytes | SHA-256 |
|---|---:|---|
| `static_hetero_dekker_60_4_124m_7630steps_s0.pt` | `324,478,206` | `785894d189a675746d12c9e7f04093d9adc52dd5ab6f13acd8cd204de6ba05c8` |
| `split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt` | `324,445,320` | `af4542cd734776a0fa6a961eb56c2c438426c2ab7caeeb1016031cffb190ceac` |

---

## 3. Provenance Clarification for `results/fineweb_124m_wallclock_rope.json` (`v0.6.3`)

Per Gate 1 frozen-artifact rules, `results/fineweb_124m_wallclock_rope.json` (committed in `v0.6.3`) is preserved untouched on `main`. For audit clarity: its `8,800`-step (`576.72M`-token) `standard_rope` checkpoint (`standard_rope_124m_wallclock_8800steps_s0.pt`, SHA-256 `61119269b84999dc51892ae1921f41ee4b8933ac34021f0bab5b7fe589fdbfc9`) completed training cleanly in Modal app `ap-HqWCYRNS8hCSe1AGlRvmoJ` (`1,180.0s` H100 pretraining wall-clock) before a post-training `set_rope_scaling` argument typo interrupted evaluation. Rather than re-spending GPU compute to retrain, evaluation ran via `modal_v063_closure.py --eval-only-job-b` (`ap-8Ul3Ej43t7DYfykIhTH5Fg`, `135.06s`), which reloaded the committed checkpoint with `strict=True`, recorded `"loss_log": []`, and populated `"pretrain_sec": 1180.0` from the completed training job's log. By contrast, both `v0.6.4` training records (`v064_b2_static_hetero_124m.json` and `v064_b3min_rolesplit_qk_124m.json`) were trained and evaluated in single uninterrupted detached jobs (`ap-1KwCEjQD6Yg2UWPU8dN8xM`) with complete step-level `loss_log` arrays and direct end-to-end wall-clock measurements.
