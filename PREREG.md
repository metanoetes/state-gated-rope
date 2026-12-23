# Pre-Registration: State-Gated RoPE Decisive Benchmark Suite

Date: 2026-12-22
Source proposal: `/Users/peterwei/wokshop/research/state-gated-rope.md` (`peterwei.org/#state-gated-rope`, commit `7d50f38`).

## 1. Hypotheses Under Test

From `state-gated-rope.md`:
1. **H1 — Redundancy-aware EMA semantic clock vs. fixed positional RoPE & stateless unary gate:**
   Accumulating gate ticks $g_t \in (0, 1)$ driven by causal EMA cosine novelty $1 - \cos(u_t, S_{t-1})$ freezes or slows phase advance across repeated bursts of content-vocabulary tokens, outperforming both fixed-step `standard_rope` and a stateless `unary_gated_qk` gate $g_t = \sigma(w^\top x_t + b)$ under variable stutter and out-of-distribution repeated filler lengths.
   - *Pass criterion:* `state_gated_qk` exceeds both `standard_rope` and `unary_gated_qk` by **≥ +0.15** absolute accuracy on OOD repeated-filler recall (`L=256, 384` in Benchmark 1) and variable-dwell semantic offset recall (Benchmark 3), while matching `standard_rope` within **±0.03** on non-repetitive ID recall (`L=16..48`).
2. **H2 — Lossless planar rotations vs. monotonic scalar exponential decay (`scalar_forget`):**
   Using the **exact same EMA-novelty gate $g_t$**, planar rotations $R(\Phi_m - \Phi_n)$ preserve unit-norm signal amplitude across novel transitions and enable interior bandpass semantic-offset tuning, whereas monotonic scalar forgetting $\prod_{t=n+1}^m (1 - g_t)^{\lambda_h}$ cannot peak at interior semantic offsets and dims early untouched facts across long streams of novel updates.
   - *Pass criterion:* `state_gated_qk` exceeds `scalar_forget` by **≥ +0.10** on interior semantic offsets (`k ∈ {4, 6, 8}` in Benchmark 3) and/or untouched early-key recall under high novel-update load (`U=24` in Benchmark 2).
3. **H3 — Value rotation (`state_gated_qkv` vs. `state_gated_qk`):**
   Rotating values via $R(+\Phi_m) \sum_n \alpha_{m,n} R(-\Phi_n) v_n$ around unmodified SDPA/FlashAttention kernels improves key–value overwrite accuracy (reducing stale-value errors) over Q/K-only rotation.
   - *Pass criterion (two-sided):* `state_gated_qkv` beats `state_gated_qk` by **≥ +0.03** on overwritten keys in Benchmark 2 **without** dropping **> 0.03** on untouched long-horizon keys (`U=24`). If full-band value rotation degrades untouched long-horizon recall by > 0.03 due to arbitrary intermediate phase drift $\Phi_m - \Phi_n$, H3 fails in its naive full-band form and records a concrete architectural trade-off.

## 2. Six Matched Model Arms

Backbone for all arms: 2-layer pre-norm causal Transformer (`d_model = 128`, `n_heads = 4`, `d_head = 32`, SwiGLU/GELU MLP `d_ff = 256`, RMSNorm, no learned absolute positional embeddings, tied or untied linear readout over vocab). RoPE base matched to training horizon (`base = 500.0`, wavelengths spanning $6.3$ to $2,200$ ticks across 16 rotary pairs per head).

1. **`standard_rope`**: Fixed-step RoPE $\Phi_{m,j} = m \cdot \theta_j$ on Q and K; unmodified `F.scaled_dot_product_attention(..., is_causal=True)`.
2. **`standard_rope_qkv`** *(factorial ablation)*: Fixed-step RoPE $\Phi_{m,j} = m \cdot \theta_j$ on Q, K, and V ($R(+\Phi_m)\text{SDPA}(R(\Phi)Q, R(\Phi)K, R(-\Phi)V)$).
3. **`unary_gated_qk`** *(paragraph 4 ablation)*: Stateless unary gate $g_{t,h} = \sigma(w_h^\top x_t + b_h) \in (0, 1)$, $\Phi_{m,h,j} = (\sum_{t \le m} g_{t,h})\theta_j$ on Q and K.
4. **`scalar_forget`** *(FoX-style scalar decay control)*: Exact same `EMANoveltyGate` module ($u_{t,h} = \text{normalize}(W_{u,h} x_t)$, $S_{t,h} = \gamma_h S_{t-1,h} + (1-\gamma_h)u_{t,h}$ via $O(\log T)$ parallel associative scan, $n_{t,h} = 1 - \cos(u_{t,h}, S_{t-1,h})$, $g_{t,h} = \tanh(\kappa_h n_{t,h})$), driving cumulative log-retention $L_{m,h} = \sum_{t \le m} \log(1 - g_{t,h}) = \sum_{t \le m} (\log 2 - \text{softplus}(2\kappa_h n_{t,h}))$ with learnable multi-timescale per-head slope $\lambda_h = \text{softplus}(\eta_h)$ added as causal attention bias $\lambda_h(L_{m,h} - L_{n,h})$.
5. **`state_gated_qk`**: Exact same `EMANoveltyGate` module driving cumulative semantic clock $C_{m,h} = \sum_{t \le m} g_{t,h}$, rotating Q and K by $\Phi_{m,h,j} = C_{m,h}\theta_j$; unmodified causal SDPA.
6. **`state_gated_qkv`**: Exact same `EMANoveltyGate` module and parameter count (zero extra parameters over `state_gated_qk`), rotating Q and K by $+\Phi_m$, pre-rotating V by $-\Phi_n$, running unmodified causal SDPA, and post-rotating SDPA output by $+\Phi_m$.

## 3. Benchmarks & Headroom Checks

All tokens (keys, values, states, distractors) are drawn uniformly from the **same content vocabulary** $\mathcal{V} = \{0, \dots, 63\}$ ($V = 64$, chance $= 1/64 = 0.0156$), plus task-cue tokens (`QUERY`, `OFFSET_k`). No dedicated `<filler>` token exists, preventing trivial token-ID filtering.

1. **Benchmark 1 — Variable-Filler Associative Recall (`variable_filler_mqar`):**
   - $M = 8$ unique keys paired with random values from $\mathcal{V}$, interleaved with distractor spans (drawn from $\mathcal{V} \setminus \{k_{1..M}\}$) of total filler length $L$, ending with `QUERY k_q -> v_q`.
   - Trained on 50% `rep` (contiguous repeated bursts of content tokens) + 50% `nonrep` (non-repetitive random content tokens) with $L \in \{16, 32, 48\}$ ($T_{\text{train}} \in [34, 66]$).
   - Evaluated zero-shot on:
     - `rep` at $L \in \{16, 48, 128, 256, 384\}$ (up to $6.1\times T_{\text{train}}$)
     - `rep_motif2` (`a b a b ...` 2-token repeating chatter, unseen during training) at $L \in \{48, 128, 256\}$
     - `nonrep` at $L \in \{16, 48, 128, 256\}$.

2. **Benchmark 2 — Key–Value Overwrite & Long-Horizon Retention (`kv_overwrite`):**
   - $K = 8$ initial KV pairs written at sequence start; 4 keys undergo $U$ overwrite events with distinct new values while 4 keys remain untouched; interleaved with `rep` or `nonrep` distractors of total length $L$. Queries target 50% overwritten keys (must predict *latest* value; older values recorded as `stale_rate`) and 50% untouched initial keys.
   - Trained with $U \in \{6, 8, 10\}$, $L \in \{16, 32, 48\}$ (50% `rep`, 50% `nonrep`).
   - Evaluated separately on `overwritten` and `untouched` splits under:
     - ID `rep` and ID `nonrep` ($U=8, L=32$)
     - OOD long repeated filler (`U=8, L=256, rep`)
     - OOD high novel-update load (`U=24, L=64, nonrep` — $3\times$ novel overwrites on the 4 active keys, testing untouched key retention and stale overwrite suppression).

3. **Benchmark 3 — Bandpass Semantic-Offset Recall (`semantic_offset`):**
   - Sequence of $N = 16$ distinct semantic states $s_1, \dots, s_{16} \in \mathcal{V}$, each dwelling for random burst length $r_i$, followed by `OFFSET_k` ($k \in \{1, 2, 4, 6, 8\}$) asking for $s_{16 - k}$.
   - Trained with $r_i \sim \text{Uniform}\{1, \dots, 5\}$.
   - Evaluated on:
     - ID variable dwell ($r_i \in \{1, \dots, 5\}$): overall, near offsets ($k \in \{1, 2\}$), and interior bandpass offsets ($k \in \{4, 6, 8\}$)
     - OOD long dwell ($r_i \in \{1, \dots, 12\}$): interior offsets ($k \in \{4, 6, 8\}$)
     - No-stutter control ($r_i = 1$ fixed): sanity check that `standard_rope` solves the task cleanly when token index equals semantic index.

## 4. Protocol, Baseline Calibration (`seed=99`), & Reproducibility

- **Baseline-only calibration (`seed=99`, gated arms untouched):** Before running any gated arm, `standard_rope` alone was checked on held-out `seed=99` (`results/pilot_seed99.json`, `results/pilot_seed99_v2.json`) to verify optimization headroom (Gate P1). Two baseline defects were fixed prior to any confirmatory run:
  1. `tok_emb` initialization changed from `0.02` (which was 50× smaller than `RMSNorm` unit RMS) to `1/√d_model`, and backbone width set to Zoology-standard `d_model = 64, n_heads = 4, d_head = 16, n_layers = 2`, parameter-matched across all 6 arms to **87,424–87,448 params** (`< 0.03%` total spread).
  2. Added an identical short-filler warmup curriculum over the first 42% of steps (`steps = 2000`) across all arms so 2-layer induction heads form reliably, reaching `0.92–0.95` ID accuracy on `mqar`, `0.86–0.89` ID accuracy on `kv_overwrite`, and `0.998` `fixed1_interior` accuracy on `semantic_offset` for `standard_rope` on `seed=99`.
- **Confirmatory grid:** `3` independent training seeds (`seeds = [0, 1, 2]`, disjoint from `seed=99`) × `6` arms × `3` benchmarks = **54 trained models** (`2000` steps, `B = 64`, `AdamW`, peak `lr = 3.5e-3` cosine-decayed to `3.5e-4`, `weight_decay = 1e-2`, grad clip `1.0`).
- **Evaluation:** Fixed deterministic evaluation sets (`N_eval = 1024` sequences per sub-condition, generated with dedicated eval seed `9999`). Report `mean ± std` and seed-by-seed paired differences across all seeds.
