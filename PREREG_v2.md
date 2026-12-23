# Pre-Registration: State-Gated RoPE v2 (`2×2` Factorial Ablation)

Date: 2026-12-22
Follows directly from `SUMMARY.md` (`results/confirmatory_3seed.json`).

## 1. Motivation & Two Orthogonal Fixes

`State-Gated RoPE v1` (`state_gated_qkv`) passed H1 and H3 and achieved `0.994` on OOD bandpass semantic-offset recall (`vs. 0.072` for `scalar_forget`), while exposing two specific geometric failure modes:
1. **$2\pi$ Phase Wrap-Around Aliasing Beyond `3×` Novel Horizons (`kv_overwrite`, `U=24 nonrep`):** Undamped planar rotations wrap ancient overwritten values ($\Delta C \cdot \theta_j \approx 2\pi$) back onto `0°`, raising stale-overwrite errors to `34.5%` (vs. `8.5%` for `scalar_forget`), compounded on `seed=2` by unconstrained slow-head drift (`γ = 0.92, κ = 1.89`).
2. **Rank-1 Vector-Mean EMA Residual Ticks on Multi-Token Loops (`mqar`, `motif2_L256`):** On alternating loops (`A B A B ...`), a 1D vector mean converges to $(u_A + u_B)/2$, leaving $\cos = 1/\sqrt{2} \approx 0.707$ and leaking `~0.29` novelty per token (`0.417` accuracy at `motif2_L256` vs. `0.931` for `scalar_forget`).

We test a `2×2` factorial on top of `state_gated_qkv` (`v1`), keeping **100% unmodified `F.scaled_dot_product_attention(..., is_causal=True)` (`attn_mask=None`)** and **$O(\log T)$ associative parallel scans**:

- **Factor A — FlashAttention-Native Spiral Damping (`+spiral`):**
  Augment `Q` and `K` with 2 non-rotary clock channels (`q_extra = [-λ_h C_m s, s]`, `k_extra = [s, λ_h C_n s]`, $s = (d_{\text{head}}+2)^{1/4}$, scaling rotary `Q` by $\sqrt{(d_{\text{head}}+2)/d_{\text{head}}}$ and padding `V` with 2 zeros), which injects exact $-\lambda_h(C_m - C_n) \le 0$ spiral anti-aliasing inside unmodified `is_causal=True` FlashAttention (`attn_mask=None`). Initialize gentle geometric slopes $\lambda_h \in [0.008, 0.12]$ and cap $\gamma_h \in (0, 0.88]$ so local bandpass resolution is preserved while $2\pi$ lap-2 wrap-around is suppressed.
- **Factor B — Gram Subspace EMA Gate (`+gram_ema`):**
  Project `x_t` to unit vectors $u_{t,h} \in \mathbb{R}^{d_g}$ ($d_g = 12$) and run the exact same $O(\log T)$ Kogge-Stone parallel EMA scan on flattened outer products $M_{t,h} = \gamma_h M_{t-1,h} + (1-\gamma_h) u_{t,h} u_{t,h}^\top \in \mathbb{R}^{12 \times 12}$ (`144` floats/head). Compute trace-normalized subspace resonance $r_{t,h} = \frac{u_{t,h}^\top M_{t-1,h} u_{t,h}}{\text{tr}(M_{t-1,h}) + \varepsilon}$ (`1.0` on `A A`, `0.50` on `A B A B`, `0.33` on `A B C A B C`, `~0.083` on random novel tokens) and thresholded novelty $n_{t,h} = \text{ReLU}(1 - \tau_h r_{t,h})$ with $\tau_{\text{init}} \in [1.1, 1.6, 2.3, 3.1]$ across heads ($\gamma_h \in (0, 0.88]$).

## 2. Three New Parameter-Matched Arms (Compared 1-to-1 Against `v1` & `scalar_forget`)

All arms matched to **`~82,896` trainable parameters** (`<0.05%` spread), identical `2000` training steps, batch size `64`, seeds `[0, 1, 2]`, and deterministic eval seed `9999` (`N_eval = 1,024`) as `results/confirmatory_3seed.json`:

1. **`v2_spiral_qkv`**: Bounded Vector-Mean EMA ($\gamma_h \le 0.88$) + Spiral Damping + State-Gated Q/K+V (`27` runs total across the 3 arms × 3 tasks × 3 seeds).
2. **`v2_gram_qkv`**: Gram Subspace EMA ($d_g = 12$) + State-Gated Q/K+V (no spiral damping).
3. **`v2_full_qkv`**: Gram Subspace EMA ($d_g = 12$) + Spiral Damping + State-Gated Q/K+V.

## 3. Strict Go / No-Go Gates

A `v2` component is retained **only** if it clears its target defect gate without regressing `v1`'s core wins:
- **G1 (Wrap-Around Fix Gate, `+spiral`):** On `kv_overwrite`, `ood_updates24_nonrep_overwritten_acc` reaches **≥ 0.82** (up from `0.571` in `v1`, matching `scalar_forget`'s `0.858` within noise) with stale-overwrite error **≤ 0.12** across all 3 seeds.
- **G2 (Multi-Token Loop Gate, `+gram_ema`):** On `mqar`, `motif2_L256` reaches **≥ 0.82** (up from `0.417` in `v1`) and `rep_L384` reaches **≥ 0.85**.
- **G3 (No-Regression Gate, mandatory for `v2_full_qkv`):**
  1. `semantic_offset` OOD `dwell12` interior (`k ∈ {4,6,8}`) stays **≥ 0.97** (preserving rotary bandpass tuning that `scalar_forget` fails at `0.072`).
  2. `kv_overwrite` ID `rep` & `nonrep` overwrite accuracy stay **≥ 0.90** with stale error **≤ 0.05** (preserving rotary sharpness over `scalar_forget`'s `0.821` / `11.7%` stale error).
