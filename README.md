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

## 1. 12-Layer / 124M `FineWeb-Edu` H100 Benchmark (`500M` Tokens/Arm, `2.0B` Tokens Total)

Full pre-registration and results: [`PREREG_124M_BPE.md`](PREREG_124M_BPE.md) · [`SUMMARY_124M_BPE.md`](SUMMARY_124M_BPE.md) · [`results/fineweb_124m_confirmatory_500m.md`](results/fineweb_124m_confirmatory_500m.md).

All 4 arms share an identical 12-layer GPT-2 BPE backbone (`V = 50,304`, `d_model = 768`, `n_heads = 12`, `d_head = 64`, `T_train = 1024`, `bf16`, `torch.compile`), strictly parameter-matched to **`123.59M` parameters (`< 0.00035%` spread)** via `d_ff` adjustment and trained for **`7,630` steps (`500M` `FineWeb-Edu` tokens/arm)** on NVIDIA H100s:

| Metric (`123.59M` matched params, `500M` tok/arm) | `standard_rope` | `unary_gated_qk` | `flash_scalar_forget` (FoX) | **`v2_spiral_qkv`** |
|---|---:|---:|---:|---:|
| **Held-Out `FineWeb-Edu` Val Loss (nats)** | `3.4833` | `3.4847` | `3.5000` | **`3.4494` (`-0.0339`)** |
| **Held-Out `FineWeb-Edu` Val Perplexity** | `32.57` | `32.61` | `33.12` | **`31.48` (`-3.35%`)** |
| **KV-Overwrite `T=1024` (`1×` ID)** Prose Overwrite / Untouched | **`1.000` / `0.996`** | `0.984 / 0.961` | `0.938 / 0.996` | `0.992 / 0.984` |
| **KV-Overwrite `T=2048` (`2×` OOD)** Prose Overwrite / Untouched | `0.231 / 0.480` | `0.781 / 0.660` | `0.633 / 0.734` | **`0.949 / 0.984`** |
| **KV-Overwrite `T=2048` (`2×` OOD)** Boilerplate Overwrite / Untouched | `0.231 / 0.430` | `0.852 / 0.566` | `0.648 / 0.727` | **`0.961 / 0.988`** |
| **KV-Overwrite `T=4096` (`4×` OOD)** Prose Overwrite / Untouched | `0.156 / 0.270` | `0.469 / 0.406` | `0.559 / 0.227` | **`0.812 / 0.953`** |
| **KV-Overwrite `T=4096` (`4×` OOD)** Boilerplate Overwrite / Untouched | `0.113 / 0.270` | `0.469 / 0.184` | `0.543 / 0.172` | **`0.785 / 0.945`** |
| **Stale-Memory Error (`T=2048` / `T=4096` Prose, lower is better)** | `0.668 / 0.449` | `0.148 / 0.363` | `0.297 / 0.250` | **`0.051 / 0.176`** |
| **12-Layer Clock Hierarchy (`Gate B3`, peak boundary lift)** | — | `12/12` (`1.383×`) | `12/12` (`1.471×`) | **`12/12` (`1.486×`)** |
| **Compiled H100 `bf16` Throughput (`tok/sec` @ `T=1024`)** | `496,879` (`1.00×`) | `454,107` (`0.91×`) | `415,695` (`0.84×`) | `372,977` (`0.75×`) |

---

## 2. 81-Model Synthetic Benchmark Summary (`9 Arms × 3 Benchmarks × 3 Seeds`)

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

# Full 4-arm 500M-token/arm (2.0B total) 124M FineWeb-Edu sweep across parallel H100s (~$6.40)
modal run modal_fineweb_124m.py --mode confirmatory_500m --max-dollars 20.0
```
