# Artifact Provenance Addendum (`v0.6.3`): Recovered `127M` GQA JSON, Checkpoint SHA-256 Hashes, Live H100 Triton Parity, & Wall-Clock-Matched `124M` RoPE Control

- **Date:** `2026-12-28`
- **Parent Frozen Manifest:** [`MANIFEST.md`](MANIFEST.md) *(remains untouched per Gate 1 `origin/main` integrity)*
- **Runner:** [`../../modal_v063_closure.py`](../../modal_v063_closure.py)

---

## 1. New Archived Raw JSON Artifacts (`v0.6.3`)

| Audit / Control | Raw JSON | Hardware / Spend | Key Result |
|---|---|---|---|
| **Recovered `v0.5` `127M` `8:4` GQA `85/15` Pre-Flight + Checkpoint SHA-256 Registry** | [`../gqa127m_v22_preflight_recovered.json`](../gqa127m_v22_preflight_recovered.json) | `NVIDIA H100 80GB HBM3` (`246.7s`, `$0.295` incl. Triton parity) | Reloaded all `4` persisted `.pt` checkpoints with `strict=True`, reproducing every §5.5 headline metric (`standard_gqa_rope` `3.4087`, `split_ema2_linear_gqa` `3.3729`, `split_ema2_hybrid_vault_gqa` `3.3668`, `split_ema2_jacobian_gqa` `3.3702`) + SHA-256 hashes of all `4` `127M` and `14` `124M` checkpoints. |
| **Live H100 CUDA Triton Fwd/Bwd & `bf16`-TC EMA Parity Audit** | [`../h100_triton_parity.json`](../h100_triton_parity.json) | `NVIDIA H100 80GB HBM3`, PyTorch `2.16.0+cu132`, Triton active (`bpe_124m` & `gqa_v21`) | **`22/22` passed:** all 7 Triton ops (`fp32` `rel_l2 ≤ 3e-7`; `bf16` `rel_l2 ≤ 2.7e-3`, `gqa_v21 ≤ 1.6e-5`), single-kernel `T=1` decode vs. prefill (`max_abs ≤ 2e-7`), end-to-end `HelicalStateGatedGQA` `bf16` fwd/bwd (`rel_l2 ≤ 2.5e-4`), and `_chunked_ema_prev_scan_bf16_tc` up to `T = 4,096` (`rel_l2 ≤ 5.7e-3`). |
| **Wall-Clock-Matched `124M` `standard_rope` Control (`8,800` steps = `576.72M` tok = `1.1533×`)** | [`../fineweb_124m_wallclock_rope.json`](../fineweb_124m_wallclock_rope.json) | `NVIDIA H100 80GB HBM3` (`1,180.0s` train + `135.1s` eval, `$1.57` total) | Matches/exceeds `v2_spiral_62_2` (`1.1275×` throughput / `1.1514×` `pretrain_sec`) and `split_ema2_rolesplit_60_4` (`1.100×`). `1.31M: 3.4503`, `5M: 3.4552` (ties `v2_spiral_62_2` `3.4561`, still trails `split_ema2_rolesplit_60_4` `3.4503` `s0` / `3.4527` `3s`), `WT-103: 60.10` (trails `58.46–59.11`), `LAMBADA: 18.26% / 153.2` (trails `138.0–142.6`), `16k` `n=64` doc `Q4: 6.536` raw (`3.672` YaRN), frozen `16k` prose recall `9.4% / 6.2%`. |

---

## 2. Persisted Modal Volume Checkpoint SHA-256 Hashes (`state-gated-rope-fineweb-cache`)

### `127M` `8:4` GQA `85/15` Prose+Code Pre-Flight (`checkpoints_gqa_v22_preflight/`)
| Checkpoint | Bytes | SHA-256 |
|---|---:|---|
| `standard_gqa_rope_seed0.pt` | `357,092,186` | `b3d1a1193916ec8949f5a23edc66edb0e27f258f362294ba6a15265aa72f7485` |
| `split_ema2_linear_gqa_seed0.pt` | `357,082,450` | `e6a806ddabd92102642f85a209d68086a3eb5dc89ba8e396a9d0cf504e96c28a` |
| `split_ema2_hybrid_vault_gqa_seed0.pt` | `357,136,160` | `e95de839003e9afe20661a8c43b42fb98a511c12a6a74a8995a1d4fe6438d15d` |
| `split_ema2_jacobian_gqa_seed0.pt` | `357,082,604` | `5d4b03362a550be68fc438d56ec0bfdfa93be61c012fbe27ff1b2e7432f1beb8` |

### `124M` `FineWeb-Edu` Checkpoints (`checkpoints/`)
| Checkpoint | Bytes | SHA-256 |
|---|---:|---|
| `standard_rope_124m_7630steps_s0.pt` | `324,468,634` | `cfdc4e9942e60d297148533aba754da075c8b4b29a633d8ccc426e26965926ed` |
| `standard_rope_124m_wallclock_8800steps_s0.pt` | `324,467,844` | `61119269b84999dc51892ae1921f41ee4b8933ac34021f0bab5b7fe589fdbfc9` |
| `irope_3to1_124m_7630steps_s0.pt` | `324,468,391` | `66efcddcf2b8d7b873ec43869e605323a8a025b09980d6301d6cd2515a2eab68` |
| `fox_dekker_scalar_124m_7630steps_s0.pt` | `324,476,918` | `0281c1d2cacb34f23ae8b9357c27a5b882aaa2db73646feaacf19ede59c8c20a` |
| `fixed_spiral_62_2_124m_7630steps_s0.pt` | `324,472,842` | `04ec7de98bd52199a3e159e7bdda1e1d6d4be435eeb0555174f736a494c99f9c` |
| `unary_spiral_dekker_60_4_124m_7630steps_s0.pt` | `324,481,696` | `396a9b8c404661f706189dff274245e515a23e45a7397ab052d2eb08d98e26d8` |
| `v2_spiral_62_2_124m_7630steps_s0.pt` | `324,484,514` | `0e11b1f0001162a19e9543f8aa189381db068cf3cef2e94a6fa76226733d83da` |
| `v2_spiral_dekker_60_4_124m_7630steps_s0.pt` | `324,485,481` | `b622a26e2c31d45ffbca8a646c174ce7f97c67016ca3088d0e728be17f17b832` |
| `v21_floor_dekker_60_4_124m_7630steps_s0.pt` | `324,489,489` | `e0fd186358a62bec51e14d42c051857db8510558b5006623f789c9ac69fca184` |
| `hybrid_dekker_60_4_124m_7630steps_s0.pt` | `324,493,294` | `11941327b0e2ee64dece321d3e91e235880b22ff6f3cd134e3fed75bcb111e86` |
| `split_ema2_unary10_dekker_60_4_124m_7630steps_s0.pt` | `324,448,698` | `94e46677eef95bb3819a94568fc88b1236d5b00b97f7d49d646bf5dd799e24ad` |
| `v21_rolesplit_dekker_60_4_124m_7630steps_s0.pt` | `324,490,053` | `06d87aee46c7ff5a3769020060592ae4445507b0558a1dd7fb48654be002db56` |
| `split_ema2_rolesplit_60_4_124m_7630steps_s0.pt` | `324,446,301` | `908e4690d1d534b28ca1504b425ae3746f0e68257d8d1636a4e99c133a407910` |
| `split_ema2_rolesplit_60_4_124m_7630steps_s1.pt` | `324,446,301` | `3a7741391afb5fe9e0c037ecff6eb22e5f46bf6a5591cd394d4f8a95a7add0b2` |
| `split_ema2_rolesplit_60_4_124m_7630steps_s2.pt` | `324,446,301` | `c35fac66172bcc0caa4bf23cb22127825bf78de537b0e704026b42731d5ce187` |
