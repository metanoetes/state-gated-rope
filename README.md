# State-Gated RoPE

**Helical State-Gated Rotary Position Embeddings (`v2_spiral_62_2` & `v2_spiral_qkv`)**: replacing fixed token-index counting in RoPE with a causal EMA cosine-novelty semantic clock, FlashAttention-compatible Value rotation, and 2-channel helical anti-aliasing—retaining `O(log T)` / two-level TensorCore parallel chunk scan pretraining, `O(1)` (`33`-float/head) immutable KV-cache inference state, and **100% unmodified Hopper cuDNN FlashAttention-3 (`d_head = 64`, `is_causal=True`)** execution at **`~90%` native H100 throughput**.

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

## 1. 12-Layer / 124M `FineWeb-Edu` H100 Benchmark (`23` Runs × `500M` Tokens = `11.5B` Tokens Total, `~4 tok/param`)

Full pre-registration, manuscript, compiled PDF, scaling plan, and results: [`PAPER.md`](PAPER.md) · [`paper/state_gated_rope.pdf`](paper/state_gated_rope.pdf) · [`paper/main.tex`](paper/main.tex) · [`PREREG_124M_BPE.md`](PREREG_124M_BPE.md) · [`SCALING_PLAN_350M_1P3B.md`](SCALING_PLAN_350M_1P3B.md) · [`SUMMARY_124M_BPE.md`](SUMMARY_124M_BPE.md) · [`results/reviewer2_v04_closure_124m.md`](results/reviewer2_v04_closure_124m.md) · [`results/rolesplit_closure_124m.md`](results/rolesplit_closure_124m.md) · [`results/decisive_closure_124m.md`](results/decisive_closure_124m.md) · [`results/audit_closure_124m.md`](results/audit_closure_124m.md) · [`results/reviewer2_closure_124m.md`](results/reviewer2_closure_124m.md) · [`GRANT_SUBMISSION_READY.md`](GRANT_SUBMISSION_READY.md) · [`LICENSE`](LICENSE).

![124M FineWeb-Edu Pretraining Loss & Held-Out Perplexity](paper/figures/fig1_fineweb_124m_loss.svg)

![Unprobed Zero-Shot Per-Position Cross-Entropy L(t) Across t = 1..4096](paper/figures/fig4_per_position_loss_4096.svg)

![Zero-Shot Real-Prose Long-Context KV-Overwrite & Untouched Retention](paper/figures/fig2_long_context_kv_4096.svg)

![Unsupervised 12-Layer Linguistic Clock Hierarchy & Boundary Lift](paper/figures/fig3_clock_hierarchy_12layer.svg)

All arms share an identical 12-layer GPT-2 BPE backbone (`V = 50,304`, `d_model = 768`, `n_heads = 12`, `d_head = 64`, `T_train = 1024`, `bf16`, `torch.compile`), strictly parameter-matched to **`123.59M` parameters (`< 0.00035%` spread)** via `d_ff` adjustment (`2880` vs. `3072`) and trained for **`7,630` steps (`500M` `FineWeb-Edu` tokens/run)** on NVIDIA H100s:

| Metric (`123.59M` matched params, `500M` tok/run) | `standard_rope` (`3` seeds) | `unary_gated_qk` (`s0`) | `flash_scalar_forget` (`s0`) | `v2_spiral_qkv` (`s0`, `D_aug=80`) | **`v2_spiral_62_2` (`3` seeds, `d_head=64`)** |
|---|---:|---:|---:|---:|---:|
| **Held-Out `FineWeb-Edu` Val Loss (nats)** | `3.4861 ± 0.0034` | `3.4847` | `3.5000` | **`3.4494`** | **`3.4530 ± 0.0016` (`Δ = -0.0332`)** |
| **Held-Out `FineWeb-Edu` Val Perplexity** | `32.66 ± 0.11` | `32.61` | `33.12` | **`31.48`** | **`31.59 ± 0.05` (`-3.27%`)** |
| **Unprobed `L(t)` `1..1k` → `3k..4k` (`4×` OOD Stream, nats ↓)** | `3.4932 → 5.9661` (`PPL 390.0`) | — | — | — | **`3.4656 → 3.4334` (`PPL 31.0`, `12.6×`↓)** |
| **Unprobed `L(t)` `1..1k` → `3k..4k` (`4×` Contiguous Single-Doc ↓)** | `3.4924 → 5.6354` (`PPL 280.2`) | — | — | — | **`3.4601 → 3.4656` (`PPL 32.0`, `8.8×`↓)** |
| **KV-Overwrite `T=1024` (`1×` ID)** Prose Over / Untouch | **`0.992` / `0.966`** | `0.984 / 0.961` | `0.938 / 0.996` | `0.992 / 0.984` | `0.970 /` **`0.995`** |
| **KV-Overwrite `T=2048` (`2×` OOD)** Prose Over / Untouch | `0.247 / 0.466` | `0.781 / 0.660` | `0.633 / 0.734` | **`0.949 / 0.984`** | **`0.915 / 0.982`** |
| **KV-Overwrite `T=2048` (`2×` OOD)** Boilerplate Over / Untouch | `0.263 / 0.392` | `0.852 / 0.566` | `0.648 / 0.727` | **`0.961 / 0.988`** | **`0.927 / 0.993`** |
| **KV-Overwrite `T=4096` (`4×` OOD)** Prose Over / Untouch | `0.137 / 0.191` | `0.469 / 0.406` | `0.559 / 0.227` | `0.812 /` **`0.953`** | **`0.853` / `0.897`** |
| **KV-Overwrite `T=4096` (`4×` OOD)** Boilerplate Over / Untouch | `0.109 / 0.199` | `0.469 / 0.184` | `0.543 / 0.172` | `0.785 /` **`0.945`** | **`0.867` / `0.944`** |
| **Prose Stale-Memory Error (`T=2048` / `T=4096`, lower is better)** | `0.632 / 0.453` | `0.148 / 0.363` | `0.297 / 0.250` | **`0.051`** `/ 0.176` | `0.082 /` **`0.139`** |
| **12-Layer Clock Hierarchy (`Gate B3`, peak boundary lift)** | — | `12/12` (`1.38×`) | `12/12` (`1.47×`) | `12/12` (`1.49×`) | **`36/36` layers (`1.53×–1.73×`)** |
| **Compiled H100 Throughput (`T=1024` / `T=4096`, `tok/s`)** | `496.9k / 401.0k` | `454.1k / —` | `415.7k / —` | `373.0k / 287.3k` | **`440.7k` (`0.89×`) / `359.1k` (`0.90×`)** |
| **Zero-Shot `WikiText-103` Test PPL / `LAMBADA` Target PPL (`s0`, ↓)** | `62.04` / `164.55` | — | — | — | **`58.73` (`-0.055` nats) / `137.98` (`-16.1%`)** |
| **Unprobed `T=16,384` (`16×` OOD) `Q4` Stream / `n=64` Single-Doc NLL (`s0`, ↓)** | `6.671 / 6.421` (`St-YaRN: 3.568 / 3.743`) | — | — | — | **`3.391` (`PPL 29.7`) / `3.474` (zero rescaling)** |

> **Unified 12-Architecture `124M` & `v0.4` Closure ([`results/decisive_closure_124m.md`](results/decisive_closure_124m.md), [`results/rolesplit_closure_124m.md`](results/rolesplit_closure_124m.md), [`results/reviewer2_v04_closure_124m.md`](results/reviewer2_v04_closure_124m.md), `23` H100 runs × `500M` tok = `11.5B` tokens at `~4 tok/param`, 14-bit Dekker `60+4` with `0` dead QKV weights & `97.7%–100.0%` `bf16` KV agreement):** Across all `5.00M` disjoint `FineWeb-Edu` tokens, all eight data-dependent Helical State-Gated RoPE variants (`3.4503–3.4577`) beat `standard_rope` (`3.4868`), global-RoPE `3:1` RoPE:NoPE **`irope_3to1`** (`3.4928`, `123,587,328` params, `WT-103 61.88`, `LAMBADA 150.1`; SmolLM3-style without local sliding windows), authentic unclamped 14-bit Dekker `FoX` (`3.4746`), and constant-clock `fixed_spiral_62_2` (`3.4723`). Across **3 seeds (`s0, s1, s2`)**, role-split **`split_ema2_rolesplit_60_4`** (`451.7k tok/s` 3-seed mean / `453.6k` `s0`, `5.2×` smaller recurrent KV state) beats `standard_rope` on `3/3` seeds (`3.4469 ± 0.0017` vs. `3.4861 ± 0.0034` on `1.31M`, paired `Δ = -0.0392 ± 0.0025`, `t = -27.64, p = 0.0013`; full `5M` `3.4527 ± 0.0022`; `WT-103 59.11 ± 0.59`; `LAMBADA 142.6 ± 4.5`), while honestly showing `~4 tok/param` prose-only Python variance (`28.44 ± 1.95` PPL, `11.12 ± 1.33` `>=12`-indent) and `16k` untouched recall variance (`56.2% ± 21.4%` prose across `64.1% / 32.0% / 72.7%`; `+48.4 pp` on `s0` boilerplate `88.3%` vs. `39.8%` `split_ema2_unary10`). Among single-seed arms, **`unary_spiral_dekker_60_4`** is the strongest balanced all-rounder (`3.4544` FW, `59.10` WT-103, `141.3` LAMBADA, `26.73` Py PPL, `78.1% / 78.1%` `#1` streaming frozen-clock `16k` prose), `split_ema2_unary10_dekker_60_4` leads Python (`25.04` vs. `27.52` RoPE / `25.92` `irope_3to1`), and `v2_spiral_dekker_60_4` leads `>=12`-space indentation (`8.364` vs. `8.695` RoPE / `9.977` `irope_3to1`). Across **`n = 64` strictly disjoint `16k+` single documents** (`>5B` tokens past train), all helical arms hold `Q4 = 3.4425–3.5715 ± 0.051` (causal `vault_mscale` consistently improving `16k` LM NLL across `4/4` runs and improving/preserving `16k` untouched recall with a `-0.8` to `-2.4 pp` overwritten trade-off on `3/4` runs), beating `standard_rope` (`6.4209 ± 0.0510`), global-RoPE **`irope_3to1`** (`6.3258 ± 0.0462`; `+ nope_mscale`: `6.3261`), `Dynamic-YaRN` (`4.8540 ± 0.0508`), oracle `Static YaRN` (`3.7431 ± 0.0634`), and oracle `irope_3to1 + Static YaRN` (`3.6486 ± 0.0594`). While non-streaming oracle `Static YaRN` leads simple `16k` KV recall when $T$ is known upfront (`94.5% / 96.9%` prose, `96.9% / 97.7%` boilerplate; `irope_3to1 + Static YaRN`: `82.0% / 99.2%`), top helical clocks (role-split and linear) dominate append-only streaming caches (`56%–78%` untouched prose vs. `7.0%` FoX, `6.2%` fixed helix, `10.2%` RoPE, `10.9%` `irope_3to1`, `13.3%` `irope_3to1 + nope_mscale`, and `44.5%` Dynamic-YaRN overwrite collapse).

---

## 2. 81-Model Synthetic Benchmark Summary (`9 Arms × 3 Benchmarks × 3 Seeds`)

Full pre-registrations and results: [`PREREG.md`](PREREG.md) · [`PREREG_v2.md`](PREREG_v2.md) · [`SUMMARY.md`](SUMMARY.md) · [`SUMMARY_v2.md`](SUMMARY_v2.md) · [`results/all_9arms_tables.md`](results/all_9arms_tables.md).

| Condition (`mean ± std`, `ddof=1`, 3 seeds, `~82.9k` matched params) | `standard_rope` | `unary_gated_qk` | `scalar_forget` (FoX) | `state_gated_qkv` (`v1`) | **`v2_spiral_qkv`** |
|---|---:|---:|---:|---:|---:|
| **MQAR** OOD `rep_L256` | `0.179 ± 0.034` | `0.452 ± 0.227` | `0.861 ± 0.002` | `0.879 ± 0.068` | **`0.933 ± 0.009`** |
| **MQAR** OOD `rep_L384` (`6.1× T_train`) | `0.061 ± 0.028` | `0.255 ± 0.206` | `0.824 ± 0.013` | `0.784 ± 0.173` | **`0.915 ± 0.003`** |
| **MQAR** OOD `motif2_L256` (`A B A B`) | `0.183 ± 0.030` | `0.538 ± 0.205` | `0.931 ± 0.004` | `0.417 ± 0.104` | **`0.941 ± 0.004`** |
| **MQAR** OOD `nonrep_L256` (`4×` novel) | `0.210 ± 0.026` | `0.752 ± 0.165` | `0.949 ± 0.004` | `0.262 ± 0.177` | **`0.958 ± 0.003`** |
| **KV-Overwrite** ID `rep` Acc (Stale Err) | `0.905` (`0.055`) | `0.909` (`0.053`) | `0.821` (`0.117`) | `0.927` (`0.027`) | **`0.931`** (**`0.032`**) |
| **KV-Overwrite** OOD `rep_L256` Overwrite / Untouched | `0.177 / 0.018` | `0.494 / 0.439` | `0.693 / 0.787` | `0.579 / 0.748` | **`0.816 / 0.841`** |
| **KV-Overwrite** OOD `U=24 nonrep` Overwrite (Stale Err) | `0.758` (`0.127`) | `0.841` (`0.098`) | `0.858` (`0.085`) | `0.571` (`0.345`) | **`0.865`** (**`0.084`**) |
| **Semantic-Offset** OOD `dwell12` (`k ∈ {4,6,8}`) | `0.019 ± 0.004` | `0.020 ± 0.005` | `0.072 ± 0.010` | **`0.994 ± 0.004`** | **`0.992 ± 0.003`** |

---

## 3. `v2.1` Drop-In `1.3B–70B` Grouped-Query Attention (`d_head = 128`) Module ([`state_gated_rope/gqa_v21.py`](state_gated_rope/gqa_v21.py), [`results/gqa_v21_1p3b_h100_bench.md`](results/gqa_v21_1p3b_h100_bench.md))

350M & 1.2B Chinchilla scaling pre-registration, multi-GPU DDP + `64k` RULER runner, JAX/TPU Pallas `SplashAttention` port, and pretrained GQA retrofit helper: [`SCALING_PLAN_350M_1P3B.md`](SCALING_PLAN_350M_1P3B.md) · [`train_gqa_scale.py`](train_gqa_scale.py) · [`state_gated_rope/jax_gqa_v21.py`](state_gated_rope/jax_gqa_v21.py) · [`examples/hf_gqa_retrofit.py`](examples/hf_gqa_retrofit.py).

`HelicalStateGatedGQA` packages all five scaling upgrades for Llama-3 / Qwen-2.5 GQA architectures (`d_head = 128`, `H_q : H_kv` KV-group clock sharing, single fused `W_qkvu` GEMM with `0` dead weights, **role-split per-group floor** with hard-zero $\epsilon_0 \equiv 0$ on long-horizon retrieval group `0` + uncapped $\epsilon_{H_{\text{kv}}-1} \in (0, 1)$ initialized to `0.85` on the syntactic ruler group, optional **`split_ema2_linear_gqa`** mode cutting 24-layer recurrent KV state `9.0×` to `352` floats plus **`fox_dekker_gqa`** control, `124 + 4 = 128` 14-bit Dekker double-`bf16` helical split with `_apply`-preserved `fp32` `inv_freq`, and a single-kernel `@triton.jit` `T = 1` KV-cache decode op):

```python
import torch
from state_gated_rope import HelicalStateGatedGQA

attn = HelicalStateGatedGQA(d_model=2048, n_heads=16, n_kv_heads=4, d_gate=32).cuda().bfloat16()
x = torch.randn(2, 4096, 2048, device="cuda", dtype=torch.bfloat16)
out, _ = attn(x)  # Unmodified Hopper cuDNN 9 FlashAttention-3 (enable_gqa=True)
```

| `1.2B` GQA (`24L, d=2048, GQA 16:4, d_head=128`, `1,166.38M` matched params) on H100 | `standard_gqa_rope` (`d_ff=5504`) | **`helical_gqa_v21` (`d_ff=5488`, `99.71%` MLP kept)** | Parity / Precision |
|---|---:|---:|---:|
| **Compiled `bf16` Training `T = 1,024` / `4,096` / `16,384` (`tok/s`)** | `73.2k / 63.3k / 43.5k` | **`68.7k / 60.2k / 42.7k`** | **`0.939× / 0.951× / 0.980×`** |
| **Captured `CUDAGraph` `T = 1` Decode `B = 1` / `B = 32` (`KV = 4,096`, `tok/s`)** | `490.4` (`2.04 ms`) / `7,229.1` | **`474.6` (`2.11 ms`) / `7,090.1`** | **`0.968× / 0.981×`** |
| **Live `T = 65,536` (`64k`) `bf16` Decay Logit Error (`126+2` single vs. `124+4` Dekker)** | `9.2015` nats (single-`bf16` cliff) | **`0.0191` nats** (`111.6 ms`, `1.81 GB` VRAM) | **`481×` sharper** |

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
