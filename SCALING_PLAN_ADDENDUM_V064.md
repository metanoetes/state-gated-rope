# Scaling Protocol Addendum (`v0.6.4`): Static-Hetero Control, Group-Selective Value Rotation, & 2-Channel Key-Only Dekker Option

- **Date:** `2026-12-28`
- **Parent Frozen Plans:** [`SCALING_PLAN_350M_1P3B.md`](SCALING_PLAN_350M_1P3B.md) & [`SCALING_PLAN_ADDENDUM_V062.md`](SCALING_PLAN_ADDENDUM_V062.md) *(both untouched)*
- **Empirical Basis:** `v0.6.4` `124M` mechanistic closures ([`results/v064_prefix_utilization_16k.json`](results/v064_prefix_utilization_16k.json), [`results/v064_dekker_2ch_vs_4ch_h100.json`](results/v064_dekker_2ch_vs_4ch_h100.json), [`results/v064_b2_static_hetero_124m.json`](results/v064_b2_static_hetero_124m.json), [`results/v064_b3min_rolesplit_qk_124m.json`](results/v064_b3min_rolesplit_qk_124m.json))

---

## 1. Three Stage-1 (`350M`, `8B` tok, `T_train = 4,096`) Updates From `v0.6.4`

| Addition / Change | Empirical Trigger at `124M` | Role in Stage 1 (`350M` GQA) |
|---|---|---|
| **1. Add `static_hetero_gqa` Control** | `static_hetero_dekker_60_4` ($g_{l,h} \equiv \bar{g}_{l,h}$, `477.8k tok/s = 0.962×` RoPE) captured `~85%` of short-context ID NLL gain (`3.455` vs. `3.487` RoPE, `#1` `24.44` Python PPL) while collapsing to `16.4%` untouched `16k` recall and lagging on unadapted `16k` distant-bigram utilization (`+0.068` vs. `+0.114–0.179`). | Cleanly separates **dynamic content gating** from **static multi-timescale head heterogeneity** on both locked-test NLL and zero-shot `RULER` `16k–64k`. |
| **2. Group-Selective Value Rotation & Full QK-Only Ablation** | Toggling Value rotation OFF (`split_ema2_rolesplit_qk_60_4`, bit-identical `123.57M` params) eliminated `16×` out-of-distribution Value phase decoherence—reaching `136.6` LAMBADA (`#1`), `3.451` `16k` `Q4`, `+0.179` zero-adaptation `16k` distant-bigram gain (beating `2k` truncation by `+0.078` nats), and **`90.6% / 87.5%` prose & `93.0% / 90.6%` boilerplate** streaming `16k` recall (mirroring pure-NoPE group-0 speaker resumption in `124.8M` speech), trading `+0.0059` nats on `T=1024` ID NLL. | Evaluates **group-selective Value rotation** (V-rot OFF on vault group `hk=0`, ON on local/discourse groups `hk ≥ 1`) alongside full-QK-only (`V-rot OFF`) vs. full-QKV (`V-rot ON`) before locking Stage-2 `1.2B`. |
| **3. Optional 2-Channel Key-Only Dekker (`126+2`)** | Live H100 `FLASH_ATTENTION` audits confirmed that softmax-invariant 2-channel key-only Dekker (`Q=[s, s], K=[+z_hi, +z_lo]`) matches 4-channel centered Dekker in both forward and backward accuracy up to $\lambda C_T \le 2.5\times 10^4$ (`64k` tail `rel_l2 = 0.02605` vs. `0.02603` vs. `0.945` single-`bf16`), while 4-channel centering stabilizes `dC` backward past $\lambda C_T \ge 5\times 10^4$. | Retains `124+4` centered Dekker as the locked Stage-1 default (safe for extreme horizons & fast speech/ruler heads) and optionally benchmarks `126+2` key-only Dekker (reclaiming 1 rotary plane) for `T ≤ 64k` regimes. |

---

## 2. Updated Unadapted Long-Context Utilization Diagnostic

Alongside zero-shot `RULER` (`4k–64k`) and `LongBench` (`SCALING_PLAN_ADDENDUM_V062.md`), all Stage-1 and Stage-2 checkpoints will run our zero-adaptation `64k` distant-prefix utilization test (`intact` vs. `mismatched_prefix` vs. `truncated_local`, holding the immediate `4,096`-token local prefix and `1,024`-token target suffix identical, stratified on `distant_only_rare_unigram` and `distant_only_bigram` with paired per-document tests).
