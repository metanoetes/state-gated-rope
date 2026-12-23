# State-Gated RoPE

**Helical State-Gated Rotary Position Embeddings (`v2_spiral_qkv`)**: replacing fixed token-index counting in RoPE with a causal EMA cosine-novelty semantic clock, FlashAttention-compatible Value rotation, and 2-channel helical anti-aliasing—retaining `O(log T)` parallel scan depth, `O(1)` inference state, and **100% unmodified `F.scaled_dot_product_attention(..., is_causal=True)`** compatibility.

---

## Core Mechanism

1. **Causal EMA Cosine-Novelty Semantic Clock (`O(log T)` parallel scan):**
   Each attention head projects pre-norm inputs to unit vectors $u_{t,h} \in \mathbb{R}^{d_g}$ and tracks a causal exponential moving average:
   $$S_{t,h} = \gamma_h S_{t-1,h} + (1 - \gamma_h) u_{t,h}, \qquad g_{t,h} = \tanh\!\big(\kappa_h (1 - \cos(u_{t,h}, S_{t-1,h}))\big) \in [0, 1)$$
   Accumulated semantic ticks $C_{m,h} = \sum_{t \le m} g_{t,h}$ pause on redundant echoes and advance on novel state transitions.

2. **FlashAttention-Compatible Value Rotation (`Q/K+V`):**
   Extending relative phase rotation $R(\Phi_m - \Phi_n)$ ($\Phi_{m,h,j} = C_{m,h}\theta_j$) to Values stamps retrieved vectors with relative semantic phase so $180^\circ$ out-of-phase overwritten states cancel around unmodified SDPA kernels:
   $$o_m = R(+\Phi_m) \sum_{n \le m} \alpha_{m,n} R(-\Phi_n) v_n$$

3. **Helical / Spiral Anti-Aliasing Inside Unmodified FlashAttention (`v2_spiral_qkv`):**
   Pure circular rotation wraps around $2\pi$ beyond `3×` novel horizons, while pure scalar forgetting (FoX) cannot target interior semantic offsets (`7.2%` vs. `99.2%`). Appending 2 non-rotary clock coordinates to `Q` (`[-λ_h C_m s, s]`) and `K` (`[s, λ_h C_n s]`, aligned to TensorCore multiples of 16) injects exact $-\lambda_h(C_m - C_n)$ helical damping inside unmodified `is_causal=True` FlashAttention with `attn_mask=None`.

---

## 81-Model Synthetic Benchmark Summary (`9 Arms × 3 Benchmarks × 3 Seeds`)

Full pre-registrations and results: [`PREREG.md`](PREREG.md) · [`PREREG_v2.md`](PREREG_v2.md) · [`SUMMARY.md`](SUMMARY.md) · [`SUMMARY_v2.md`](SUMMARY_v2.md) · [`results/all_9arms_tables.md`](results/all_9arms_tables.md).

| Condition (`mean ± std`, 3 seeds, `~82.9k` matched params) | `standard_rope` | `unary_gated_qk` | `scalar_forget` (FoX) | `state_gated_qkv` (`v1`) | **`v2_spiral_qkv`** |
|---|---:|---:|---:|---:|---:|
| **MQAR** OOD `rep_L256` | `0.179 ± 0.028` | `0.452 ± 0.185` | `0.861 ± 0.001` | `0.879 ± 0.055` | **`0.933 ± 0.007`** |
| **MQAR** OOD `rep_L384` (`6.1× T_train`) | `0.061 ± 0.023` | `0.255 ± 0.168` | `0.824 ± 0.011` | `0.784 ± 0.141` | **`0.915 ± 0.002`** |
| **MQAR** OOD `motif2_L256` (`A B A B`) | `0.183 ± 0.024` | `0.538 ± 0.167` | `0.931 ± 0.003` | `0.417 ± 0.085` | **`0.941 ± 0.003`** |
| **MQAR** OOD `nonrep_L256` (`4×` novel) | `0.210 ± 0.021` | `0.752 ± 0.135` | `0.949 ± 0.004` | `0.262 ± 0.145` | **`0.958 ± 0.002`** |
| **KV-Overwrite** ID `rep` Acc (Stale Err) | `0.905` (`0.055`) | `0.908` (`0.053`) | `0.821` (`0.117`) | `0.927` (`0.027`) | **`0.931`** (**`0.032`**) |
| **KV-Overwrite** OOD `rep_L256` Overwrite / Untouched | `0.177 / 0.018` | `0.494 / 0.439` | `0.693 / 0.787` | `0.579 / 0.748` | **`0.816 / 0.842`** |
| **KV-Overwrite** OOD `U=24 nonrep` Overwrite (Stale Err) | `0.758` (`0.127`) | `0.842` (`0.098`) | `0.858` (`0.085`) | `0.571` (`0.345`) | **`0.865`** (**`0.084`**) |
| **Semantic-Offset** OOD `dwell12` (`k ∈ {4,6,8}`) | `0.019 ± 0.003` | `0.019 ± 0.004` | `0.072 ± 0.008` | **`0.994 ± 0.003`** | **`0.992 ± 0.002`** |

---

## Quickstart

### 1. Run Unit Tests & Synthetic Benchmarks
```bash
pytest -q
python3 modal_fineweb_124m.py --local-smoke
python3 run_benchmarks.py --arms standard_rope scalar_forget state_gated_qkv v2_spiral_qkv --seeds 0 1 2
```

### 2. Run 12-Layer / 124M `FineWeb-Edu` Benchmark on Modal H100s ([`PREREG_124M_BPE.md`](PREREG_124M_BPE.md))
```bash
# Quick H100 verification smoke test (~$0.15, ~2 min)
modal run modal_fineweb_124m.py --mode smoke --arms standard_rope,v2_spiral_qkv

# Full 4-arm 124M FineWeb-Edu sweep across parallel H100s
modal run modal_fineweb_124m.py --mode confirmatory
```
