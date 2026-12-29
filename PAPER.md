# Helical State-Gated Rotary Position Embeddings: Event-Driven Clocks, Value Transport, and Dekker Far-Mass Control in FlashAttention Kernels

**Peter Wei**  
`https://github.com/metanoetes/state-gated-rope` · `peterwei.org` · December 2026 (`v0.6.6`)

---

## Abstract

Rotary Position Embeddings (RoPE) advance phase uniformly by token index and degrade past training length. Concurrent 2026 works analyze accumulated token-dependent $SO(2)$ rotations—proving pure rotations require explicit far-mass control (Godavarti, 2026, `arXiv:2606.24975`)—and pack fixed-index biases into two attention channels (`GAPE`; Ali et al., 2026, `arXiv:2605.10414`). We introduce **Helical State-Gated RoPE**, combining a causal EMA cosine-novelty and split-depth semantic clock, 14-bit Dekker double-`bf16` helical damping, optional Value phase transport, and role-split vault/ruler heads inside an unmodified Hopper FlashAttention-3 kernel with write-once KV caches (`94%–98%` untrained `1.2B` GQA speed). Across 81 synthetic models, 28 matched `124M` `FineWeb-Edu` runs (`14.1B` tokens, `~0.2×` Chinchilla), a `127M` prose+code GQA pilot (`1.5B` tokens), and 8 matched `124.8M` speech LMs (`4.0B` tokens), ablations isolate four findings: (1) completing the `124M` `2×2` $(\text{Clock} \times \text{Value})$ factorial shows static per-head clocks—both with and without Value rotation—capture `61.9%–87.1%` of `1k` ID gains yet collapse on `16k` untouched recall (`14.8%–16.4%`) and zero-adaptation counterfactual distant facts (`+0.0002`), whereas dynamic Q/K clocks sustain `87.5%–93.0%` streaming recall, `+0.179` nats distant-bigram gain (`+0.078` over `2k`), and `+0.166` counterfactual log-odds ($p = 4.1\times 10^{-11}$, edging oracle Static YaRN); (2) frozen-Q/K perturbations prove distant Value phase noise monotonically destroys retrieval (`+0.108 → -0.026`), explaining why removing Value rotation unlocks `16×` streaming memory; (3) position-matched `1k–16k` masking distinguishes surviving (`16k` `Q4` `3.44–3.45`), accessing distant context, and benefiting overall across all targets (positive out to `4k`, then `-0.061` vs. `2k` at `16k` from vault softmax dilution; adding an FA3 virtual sink and consult gate sets `#1` `5M` FineWeb `3.441` vs. `3.455` wall-clock RoPE and `125.9` LAMBADA while trimming fixed-`16k` interference `16.7%`); and (4) calibrated speech clocks lead ID (`3.737`), `16k` (`3.765`), and `5/5` OOD regimes with `90.6%` noisy-pause suppression. Pre-registered `350M/1.2B` Chinchilla scaling on zero-shot RULER/LongBench and all-target `4k–64k` utilization is our next test.

---

## 1. Introduction

Autoregressive Transformers face a recurring tension between hardware-efficient parallel training, long-horizon memory retention, and state-transition tracking. Standard Rotary Position Embeddings (RoPE; Su et al., 2024) rotate Query and Key feature pairs by deterministic multiples of token index $m$, preserving write-once immutable KV caches and executing natively inside fused SRAM kernels (FlashAttention-2/3; Dao, 2023; Shah et al., 2024). Yet index-metronome phase imposes three structural constraints: (i) *dwell-time blindness*, where redundant spans, noisy pauses, and filler consume rotary horizon at the same rate as semantic state transitions; (ii) *strictly positive Value aggregation* ($o_m = \sum_{n \le m}\alpha_{m,n}v_n$, $\alpha_{m,n}>0$), which cannot subtractively cancel superseded bindings; and (iii) *the circular-versus-monotonic dilemma*, wherein monotonic forget gates such as FoX (Lin et al., 2025) prevent $2\pi$ wrap-around only by forfeiting interior bandpass offset tuning and decaying untouched early facts, while query-conditioned counting (CoPE; Golovneva et al., 2024) requires $O(T^2)$ position matrices incompatible with standard FlashAttention.

We address these constraints inside unmodified `is_causal=True` FlashAttention at native `d_head ∈ {64, 128}` via **Helical State-Gated RoPE** (Figure 1). Positioning directly against two concurrent 2026 preprints—**Godavarti (2026)**, who analyzes accumulated token-dependent $SO(2)$ Q/K/V rotations and proves a lower bound that pure rotations degrade at extreme lengths without explicit far-mass control, and **GAPE (Ali et al., 2026)**, which reserves two $Q/K$ coordinates for rank-2 fixed-index FlashAttention biases—our contribution targets the constructive systems-and-architecture delta neither supplies: a causal **EMA cosine-novelty Layer-0 clock** paired with split-depth residual clocks, **14-bit Dekker double-`bf16` helical far-mass control** (`60+4` / `124+4`), **role-split vault/ruler heads** derived from a formal far-mass vs. pause trade-off (Proposition 2), optional **orthogonal Value phase transport**, and **cross-modality speech codec validation**.

Across 81 synthetic Transformers, 28 matched `124M` `FineWeb-Edu` runs (`14.1B` tokens, `~0.2×` Chinchilla), a `127M` mixed prose+code GQA pilot (`1.5B` tokens), and 8 matched `124.8M` `kyutai/mimi` speech codec LMs (`4.0B` tokens), we establish three primary findings:
1. **Complete `2×2` Mechanistic Dissection & Three-Level Long-Context Hierarchy at `124M`:** Fixed uniform helical damping ($g_t \equiv 1$) flattens `16×` LM perplexity (`Q4 = 3.500` vs. `6.421` RoPE), yet is blind past `1k` (`+0.002` nats distant bigrams; `6.2%` untouched recall). Completing the `2×2` $(\text{Static/Adaptive} \times \text{Q/K vs. +V})$ factorial shows static per-head speeds ($g_{l,h} \equiv \bar{g}_{l,h}$, `0.962–0.997×` RoPE speed) capture `87.1%` (`+V`, val-calibrated) or `61.9%` (train-calibrated Q/K-only) of the equal-token `1k` ID gain, yet *both* static cells collapse on `16k` untouched recall (`16.4% / 14.8%`), lose to `2k` truncation on distant bigrams, and score `≈0.000` on zero-adaptation `16k` counterfactual distant facts. **Dynamic content-gated role-split clocks** uniquely sustain zero-adaptation `16k` distant-bigram utilization (`+0.114` to `+0.179` nats, $p < 10^{-16}$), counterfactual distant-fact recall (`+0.166` log-odds, $p = 4.1\times 10^{-11}$, beating oracle Static YaRN `+0.115`), and streaming retention (`78.9%–93.0%`). Position-matched `1k–16k` masking separates *surviving* `16k`, *accessing* distant context, and *benefiting overall*: all-target NLL improves through `4k` (`3.464 → 3.3490`) but still trails `2k` by `-0.061` nats at `16k` from vault softmax dilution on non-repeat tokens—probed further via an FA3 virtual sink and consult gate (`C3`, `#1` `5M` FineWeb `3.441` vs. `3.455` wall-clock RoPE and `125.9` LAMBADA, trimming fixed-`16k` interference `16.7%`).
2. **Causal Horizon-Dependent Value-Rotation Trade-Off:** In the 81-model synthetic `2×2` factorial, the adaptive EMA Q/K clock alone solves Semantic-Offset (`99.25%` Q/K vs. `99.35%` Q/K/V, `-0.26 pp` interaction), whereas **Clock × Value-Rotation super-additivity** appears decisively on MQAR (`+13.0` to `+25.7 pp`) and dense KV-Overwrite (`+37.7 / +54.3 pp`, cutting binding confusion `40.8% → 8.4%` before helical damping cuts stale errors `34.5% → 8.4%`). At `124M` LM scale, toggling Value rotation off on the exact same role-split backbone (`123.57M` params) eliminates `16×` phase decoherence—lifting `LAMBADA` (`136.6`), `16k` doc `Q4` (`3.451`), distant-bigram gain (`+0.179`, beating `2k` by `+0.078`), counterfactual `16k` log-odds (`+0.166` vs. `+0.017`), and streaming `16k` recall (`90.6% / 87.5%` prose, `93.0% / 90.6%` boilerplate). Holding all 12 layers' Q/K attention maps bitwise frozen inside trained `Role+V` proves the causal mechanism directly: disabling Value rotation hurts `1k` ID by `+1.629` nats, while distant-key Value phase noise ($\sigma: 0.25 \to \pi$) monotonically collapses `16k` distant-bigram contrast from `+0.108 → -0.026`.
3. **Hardware-Native Precision Law & Cross-Modality Speech Validation:** Live H100 `FLASH_ATTENTION` audits prove single-`bf16` 2-channel packing fails catastrophically by $\lambda C_T = 10^3$ (`64k` output `rel_l2 = 0.945`), whereas 14-bit Dekker packing holds `rel_l2 = 0.026` at `64k` (`0.0000`-nat numerical drift at `16k` vs. `-0.0620` single-`bf16` drift). Testing softmax row-shift invariance directly shows 2-channel key-only Dekker (`126+2`) matches 4-channel centered Dekker (`124+4`) up to $\lambda C_T \le 2.5\times 10^4$ at equal 124 content width (trained `126+2` prospective), while 4-channel centering stabilizes clock backward gradients past $\lambda C_T \ge 5\times 10^4$ via diagonal bias cancellation. On `124.8M` `kyutai/mimi` speech codecs, calibrated split-depth helical clocks lead ID (`3.737`), `16k` (`3.765` vs. `4.195` RoPE / `4.208` causal `CD-RoPE`), and `5/5` OOD `VoiceBank` regimes via learned temporal normalization and `90.6%` per-frame noisy-pause suppression (`1.009×` net clock vs. `4.604×` FoX).

---

## 2. Method

![Figure 1: Helical State-Gated RoPE Operator Dataflow & Proposition-2 Role-Split Bifurcation](paper/figures/fig0_architecture_schematic.svg)

### 2.1 Causal EMA Cosine-Novelty and Split-Depth Semantic Clocks

Given pre-norm input $x_t \in \mathbb{R}^{d_{\text{model}}}$, each head (or GQA KV group) $h$ projects an $L_2$-normalized semantic probe $u_{t,h} = W_u^{(h)} x_t / \max(\|W_u^{(h)} x_t\|_2, 10^{-8}) \in \mathbb{R}^{d_g}$ ($d_g = 32$) and tracks a causal EMA with learnable decay $\gamma_h \in (0, \gamma_{\max})$ ($\gamma_{\max} \in \{0.92, 0.95\}$):

$$S_{0,h} = \mathbf{0}, \qquad S_{t,h} = \gamma_h S_{t-1,h} + (1 - \gamma_h) u_{t,h}, \qquad g_{t,h} = \tanh\!\left(\kappa_h \operatorname{clip}\!\left(1 - \frac{\langle u_{t,h}, S_{t-1,h}\rangle}{\sqrt{\|S_{t-1,h}\|_2^2 + \delta^2}}, 0, 2\right)\right),$$

with smooth soft-normalization $\delta = 10^{-3}$ ($\delta^2 = 10^{-6}$, leaving a tiny $(1 - (1+\delta^2)^{-1/2}) \approx 5\times 10^{-7}$ residual tick on identical unit vectors; pure NoPE heads enforce exact zero ticks; Appendix B). Accumulated semantic time $C_{m,h} = \sum_{t=1}^m g_{t,h}$ defines per-plane angles $\Phi_{m,h,j} = C_{m,h}\theta_j$. On uncontextualized Layer-0 embeddings, cosine novelty pauses across repeated tokens where a token-local linear gate cannot; in deeper contextualized layers ($l \ge 2$), our **split-depth** design retains EMA at `L0–L1` and uses a `1`-float/head residual gate $g_{t,h} = \sigma(w_h^\top x_t^{(l)} + b_h)$ at `L2+`, shrinking 12-layer recurrent decode state `5.2×` (`9.0×` across 24 GQA layers).

### 2.2 Orthogonal Value Transport and 14-Bit Dekker Packing in FlashAttention

Conjugating attention by $SO(2)^{d_{\text{head}}/2}$ Value rotations yields exact relative-phase transport around black-box SDPA:

$$o_{m,h} = R(+\Phi_{m,h}) \sum_{n \le m} \alpha_{m,n,h}\, R(-\Phi_{n,h}) v_{n,h} = \sum_{n \le m} \alpha_{m,n,h}\, R(\Phi_{m,h} - \Phi_{n,h}) v_{n,h},$$

enabling $180^\circ$ destructive cancellation ($R_2(\pi) = -I_2$) of stale bindings while keeping cached $(\tilde{k}_{n,h}, \tilde{v}_{n,h})$ immutable functions of prefix $1 \dots n$. Toggling Value rotation off ($o_{m,h} = \sum_{n \le m}\alpha_{m,n,h} v_{n,h}$) eliminates the post-SDPA output rotation and prevents out-of-distribution Value phase drift at `16×` horizons (§3.2).

To supply explicit far-mass control $-\lambda_h(C_{m,h} - C_{n,h})$ ($\lambda_h = \operatorname{softplus}(\eta_h) > 0$) inside unmodified `is_causal=True` FlashAttention without $O(T^2)$ masks—extending 2-coordinate fixed-index packing (GAPE; Ali et al., 2026) to streaming prefix clocks without any $T$ denominator—we pack 14-bit Dekker (1971) double-`bf16` coordinates into the final 4 Q/K channels (`60+4` at `d_head = 64`; `124+4` at `d_head = 128`) using a compact zero-dead-weight QKV projection ($D_{\text{rot}} = d_{\text{head}} - 4$, all $d_{\text{head}}$ Value channels kept). With $z_{t,h} = \lambda_h C_{t,h}(\sqrt{d_{\text{head}}}/s_{\text{bf16}})$, exact binary $s_{\text{bf16}} \in \{181/64,\, 4.0\}$, $z_{\text{hi}} = \operatorname{bf16}(z_{t,h})$, and $z_{\text{lo}} = \operatorname{bf16}(z_{t,h} - \operatorname{fp32}(z_{\text{hi}}))$:

$$\tilde{q}_{m,h} = \Big[\sqrt{\tfrac{d_{\text{head}}}{D_{\text{rot}}}} R(\Phi_{m,h}) q_{m,h},\; -z_{m,\text{hi}},\, s_{\text{bf16}},\, -z_{m,\text{lo}},\, s_{\text{bf16}}\Big], \qquad \tilde{k}_{n,h} = \Big[R(\Phi_{n,h}) k_{n,h},\; s_{\text{bf16}},\, z_{n,\text{hi}},\, s_{\text{bf16}},\, z_{n,\text{lo}}\Big].$$

Unmodified FlashAttention-3 evaluates $\langle\tilde{q}_{m,h}, \tilde{k}_{n,h}\rangle / \sqrt{d_{\text{head}}} = a_{m,n} - \lambda_h(C_{m,h} - C_{n,h})$ to `14+` mantissa bits ($|\Delta\text{logit}| \le 2^{-15}\lambda_h C_T$; Appendix A), realizing $e^{(-\lambda_h + i\theta_j)\Delta C}$.

**Two-Channel Key-Only vs. Four-Channel Centered Dekker (Live H100 FA3 Audit):** By softmax row-shift invariance, $\operatorname{softmax}_n(a_{mn} - \lambda(C_m - C_n)) = \operatorname{softmax}_n(a_{mn} + \lambda C_n)$ identically in exact arithmetic, so $\tilde{q}_{\text{tail}} = [s_{\text{bf16}}, s_{\text{bf16}}]$ and $\tilde{k}_{\text{tail}} = [+z_{n,\text{hi}}, +z_{n,\text{lo}}]$ pack 14-bit Dekker in two channels (`62+2` / `126+2`). Live H100 `bf16` `FLASH_ATTENTION` forward+backward verification against exact `fp64` attention (Appendix A, Table A1) confirms: (i) single-`bf16` 2-ch fails by $\lambda C_T = 10^3$ (`64k` `rel_l2 = 0.945`); (ii) 2-ch key-only Dekker matches 4-ch centered Dekker up to $\lambda C_T \le 2.5\times 10^4$ (`64k` tail `rel_l2 = 0.02605` vs. `0.02603`, `13.7` vs. `13.5 ms` fwd), reclaiming one rotary plane for `350M/1.2B`; and (iii) past $\lambda C_T \ge 5\times 10^4$, 4-ch centering stabilizes clock gradients $dC$ (`2.7×–5.0×` lower error at `50k–100k`; `0.96` vs. `4.2e4` blowup at `250k`) because $(-dq_m + dk_m)$ cancels diagonal `bf16` softmax-backward bias identically.

### 2.3 Far-Mass vs. Pause Tension and Role-Split Head Design

**Proposition 2 (Far-Mass vs. Pause Tension).** *Suppose content logits satisfy $|a_{m,n}| \le B$ and every clock increment satisfies $g_t \ge \varepsilon > 0$. Then for any decay $\lambda > 0$ and lag $L \ge 1$:*

$$\sum_{n \le m - L} \alpha_{m,n} \;\le\; e^{2B}\,\frac{e^{-\lambda\varepsilon L}}{1 - e^{-\lambda\varepsilon}}.$$

*Conversely, if a clock pauses arbitrarily long ($g_t \equiv 0$, constant logits), the fraction of attention mass older than the last $L$ tokens is $(T - L)/T$ (`93.75%` at $T = 16,384, L = 1,024$), so uniform token-distance far-mass control vanishes as $\varepsilon \to 0$ (proof in Appendix B).*

**Remark 1 (Vault Softmax Dilution Ceiling).** Even under an ideally paused vault clock ($g_t \equiv 0$), pausing prevents positional aging but not softmax competition: with $M$ distractors sharing a clock coordinate and content-logit margin bounded by $D$, $\alpha_{\text{target}} \le (1 + M e^{-D})^{-1}$ (`28.3%` at $M=1{,}024, D=6$; `2.40%` at $M=16{,}384$; `0.61%` at $M=65{,}536$), requiring $D \ge \ln M$ (`9.70` at `16k`) to hold `50%` mass. This explains both `vault_mscale` and the non-repeat interference boundary at `16k` (§3.2).

Proposition 2 derives **role-splitting** from first principles: assigning `25%` of heads (GQA group `hk = 0`) as hard-zero-floor **Vault heads** ($\varepsilon_0 \equiv 0, \lambda_0 \approx 5\times 10^{-4}$; optionally pure NoPE) preserves untouched early facts across arbitrary pauses, while assigning remaining heads (`hk ≥ 1`) positive floors and faster decay guarantees Proposition 2 exponential far-mass decay and exact indentation counting. Zero-retrain causal `vault_mscale` rescales vault rotary $Q$ channels by $(1 + 0.1\ln\max(1,(t+1)/T_{\text{train}}))^2$ without modifying cached keys. As a FlashAttention-native abstention probe (§3.2), we also test an unmodified-FA3 `(T+1)` zero-value 14-bit virtual sink ($b_h$ encoded in existing Dekker $s_{\text{bf16}}$ slots `d-3, d-1`, $v_{\text{sink}} = \mathbf{0}$) paired with a query consult gate $\rho_{m,h} = \sigma(w_h^\top x_m + c_h)$.

### 2.4 Parallel EMA Scans and Fused Triton Kernels

On CUDA at $T \ge 2048$, `_TritonEMAPrevFn` computes the exact causal EMA scan in $O(T)$ time and memory; for short sequences ($T \le 1024$) and the pure-PyTorch fallback (`_chunked_ema_prev_scan_bf16_tc`), partitioning into $N_c = \lceil T/C\rceil$ chunks ($C = 128$) combines `bf16` TensorCore intra-chunk GEMMs with an exact `fp32` $N_c \times N_c$ inter-chunk GEMM ($O((T/C)^2)$ in chunk count, negligible for $T \le 4096$ where $N_c \le 32$, and `3.65×` faster than sequential loops). Single-pass Triton custom ops fuse Q/K/(optional V) rotary transforms, Dekker packing, layout transposes, and `T = 1` KV-cache decode. Live H100 forward+backward parity passes **`24/24` checks** (`results/h100_triton_parity.json` + `results/v064_dekker_2ch_vs_4ch_h100.json`: `fp32` `rel_l2 ≤ 3e-7`, `bf16` `≤ 2.7e-3`, `T = 1` decode `max_abs ≤ 2e-7`, `bf16`-TC EMA up to `T = 4096` `rel_l2 ≤ 5.7e-3`).

---

## 3. Experiments

### 3.1 81-Model Synthetic `2×2` Factorial Dissection

Across 81 parameter-matched 2-layer Transformers (`~82.9k` params, 9 arms × 3 tasks × 3 seeds), holding damping off yields the exact Clock × Value-Rotation interaction $I = (A_{\text{EMA},V} - A_{\text{EMA},0}) - (A_{\text{fixed},V} - A_{\text{fixed},0})$:

| Condition (`mean ± std`, 3 seeds) | Fixed RoPE | Fixed + V | FoX (EMA) | EMA Q/K | EMA Q/K+V | $I$ (pp) | **Helical EMA + V** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MQAR** OOD `rep_L256` | `.179 ± .034` | `.157 ± .010` | `.861 ± .002` | `.772 ± .107` | `.879 ± .068` | `+13.0` | **`.933 ± .009`** |
| **MQAR** OOD `rep_L384` (`6.1×`) | `.061 ± .028` | `.057 ± .011` | `.824 ± .013` | `.533 ± .206` | `.784 ± .173` | **`+25.7`** | **`.915 ± .003`** |
| **MQAR** OOD `motif2_L256` (`ABAB`) | `.183 ± .030` | `.162 ± .023` | `.931 ± .004` | `.206 ± .085` | `.417 ± .104` | **`+23.2`** | **`.941 ± .004`** |
| **MQAR** OOD `nonrep_L256` (`4×`) | `.210 ± .026` | `.188 ± .020` | `.949 ± .004` | `.119 ± .049` | `.262 ± .177` | **`+16.5`** | **`.958 ± .003`** |
| **Overwrite** ID `rep` Acc (Stale ↓) | `.905` (`.055`) | `.888` (`.065`) | `.821` (`.117`) | **`.931`** (**`.024`**) | `.927` (`.027`) | `+1.3` | **`.931`** (`.032`) |
| **Overwrite** OOD `rep_L256` Over/Unt. | `.177 / .018` | `.238 / .011` | `.693 / .787` | `.607 / .603` | `.579 / .748` | `-9.0 / +15.2` | **`.816 / .841`** |
| **Overwrite** OOD `U=24` Over (Stale ↓) | `.758` (`.127`) | `.662` (`.139`) | `.858` (`.085`) | `.290` (`.302`) | `.571` (`.345`) | **`+37.7`** | **`.865`** (**`.084`**) |
| **Overwrite** OOD `U=24` Untouched | `.353 ± .045` | `.095 ± .008` | `.649 ± .009` | `.429 ± .189` | **`.714 ± .066`** | **`+54.3`** | `.677 ± .016` |
| **Semantic-Offset** OOD `dwell12` | `.019 ± .004` | `.023 ± .010` | `.072 ± .010` | **`.993 ± .009`** | **`.994 ± .004`** | `-0.3` | **`.992 ± .003`** |

1. **Adaptive Q/K Clock Alone Solves Bandpass Offset Tracking:** `EMA Q/K` reaches `99.25%` vs. `99.35%` with Value rotation ($I = -0.26\text{ pp}$), separating oscillatory phase tuning from monotonic `FoX` (`7.2%`); note that because the generator uses runs of identical symbols, a deterministic token-change counter could also track these boundaries.
2. **Clock × Value-Rotation Super-Additivity on Associative Binding:** Value rotation hurts fixed RoPE yet boosts undamped EMA by `+13.0` to `+25.7 pp` on MQAR and `+37.7 / +54.3 pp` on `U=24` KV-Overwrite.
3. **Binding vs. Eviction Error Decomposition:** On `U=24` non-repeating overwrites, undamped Value rotation cuts "other" binding confusion (`40.76% → 8.40%`) while slightly raising stale errors (`30.21% → 34.50%`); adding helical damping then cuts stale errors `4.1×` (`34.50% → 8.37%`) to reach `86.52%`.

### 3.2 `124M` `FineWeb-Edu` Complete `2×2` Factorial, Causal Audits, & `16k` Utilization

Across 28 matched `124M` GPT-2 BPE H100 runs (`T_train = 1024`, `500M` tok/run ≈ `4 tok/param`, `123.57M–123.59M` params, plus one `+15.3%` wall-clock RoPE control; `14.1B` tokens total; full 16-arm archive in Appendix C):

![Figure 2: 124M FineWeb-Edu Pretraining Loss & Validation Perplexity](paper/figures/fig1_fineweb_124m_loss.svg)

| Architecture Ladder (Matched `123.6M` Params) | `5M` FW NLL (`PPL`) ↓ | WT-103 PPL ↓ | LAMB. PPL ↓ | Py PPL / `≥12`-Ind ↓ | `n=64` `16k` Doc `Q4` ↓ | `16k` Prose Over/Unt. ↑ | `16k` Boiler Over/Unt. ↑ | H100 `1k` tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard RoPE (`500M` tok) | `3.487` (`32.7`) | `62.04` | `164.5` | `27.52 /` **`8.69`** | `6.421` | `.086 / .102` | `.086 / .078` | **`497k`** |
| ↳ + Wall-Clock (`576.7M`, `1.153×`) | `3.455` (`31.7`) | `60.10` | `153.2` | `26.04 / 10.07` | `6.536` | `.094 / .062` | `.047 / .102` | `1,180 s` |
| ↳ + Static YaRN (oracle `L_eval`) | — | — | — | — | `3.743` | **`.945 / .969`** | **`.969 / .977`** | — |
| `3:1` RoPE:NoPE (global, raw) | `3.493` (`32.9`) | `61.88` | `150.1` | `25.92 / 9.98` | `6.326` | `.094 / .109` | `.094 / .062` | `494k` |
| FoX (14-bit Dekker scalar forget) | `3.475` (`32.3`) | `61.52` | `161.3` | `27.67 / 10.93` | **`3.417`** | **`.984`** `/ .070` | `.961 / .156` | `473k` |
| Fixed Uniform Helix ($g_t \equiv 1$, V-rot) | `3.472` (`32.2`) | `61.84` | `165.4` | `26.84 / 8.93` | `3.500` | `.508 / .062` | `.539 / .070` | `481k` |
| Static Hetero + V-Rot (`B2`, val-cal) | `3.455` (`31.7`) | `59.59` | `142.1` | **`24.44`** `/ 9.72` | `3.586` (`3.533` +vm) | `.742 / .164` | `.820 / .164` | `478k` |
| Static Hetero, No V-Rot (`C2`, train-cal) | `3.464` (`32.0`) | `60.07` | `155.1` | `32.55 / 9.36` | `3.524` (`3.529` +vm) | `.945 / .148` | `.906 / .148` | `496k` |
| Helical EMA (all-layer, `3s` `1.31M`: `3.453`) | `3.456` (`31.7`) | `58.73` | `138.0` | `27.27 / 8.73` | `3.474` | `.914 / .398` | `.953 / .602` | `441k` |
| **Role-Split Adaptive + V-Rot** (`s0` / `3s`) | `3.450 / 3.453` | `58.46 / 59.11` | `138.0 / 142.6` | `28.11 / 28.44` | `3.524 / 3.488` (+vm) | `.846 / .562` (`3s`) | `.729 / .669` (`3s`) | `452k` |
| **Role-Split Adaptive, No V-Rot** (`B3-min`) | `3.456` (`31.7`) | `59.45` | `136.6` | `27.34 / 11.67` | `3.468` (`3.451` +vm) | **`.906 / .875`** | **`.930`** `/ .906` | `454k` |
| **Role-Split No V-Rot + Sink/Consult** (`C3`) | **`3.441`** (**`31.2`**) | **`57.80`** | **`125.9`** | `24.73 / 10.37` | `3.450` (**`3.439`** +vm) | `.836 / .789` | `.867 /` **`.922`** | `423k` |

*Paired 3-seed `1.31M` wins vs. RoPE (`3.4861 ± 0.0034`): Helical EMA `3.4530 ± 0.0016` ($p = 0.0070$); Role-Split + V-Rot `3.4469 ± 0.0017` ($p = 0.0013$). `16k` KV Recall measures `1k → 16k` length generalization under 400-step frozen-clock supervised task adaptation (`99.45%` backbone weights trainable at $T \le 1024$; `n_eval = 128`, `8.3%` chance).*

**Zero-Adaptation `16k` Context Utilization, Position-Matched Local Masking (`C1b`), & Counterfactual Distant Facts (`C1c`):** Holding the `1,024`-token target suffix (`65,536` tokens total) and immediate `1,024`-token local prefix identical across `intact_16k`, `mismatched_prefix_16k`, `truncated_2k`, and fixed-`16k` `Mask2k` (masking keys `[0, 14336)` with zero position/clock reset), alongside `n = 128` balanced zero-adaptation counterfactual swaps where *only* one distant fact token changes:

| Unprobed Model (`T_train = 1024`) | All `16k` Intact ↓ | All `2k−16k` ↑ | All `Mask2k−16k` ↑ | Bigram `Mis−16k` ↑ | Bigram `2k−16k` ↑ | Bigram `Mask2k−16k` ↑ | CF $\Delta_{\mathrm{cf}}$ `1k / 16k` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard RoPE (collapsed LM) | `6.439` | `-2.125` | `-2.125` | `+.588` | `-1.823` | `-1.822` | `+.538 / +.007` |
| Static YaRN (oracle `L_eval`) | `3.699` | `-.305` | `-.118` | **`+.528`** | **`+.172`** | **`+.311`** | `+.538 / +.115` |
| Fixed Uniform Helix ($g_t \equiv 1$, `62+2`) | `3.467` | `-.064` | `-.002` | `+.002` | `-.067` | `+.004` | `+.179 / -.000` |
| FoX (Dekker scalar forget) | **`3.374`** | **`+.002`** | **`+.002`** | `+.090` | `+.060` | `+.060` | **`+8.134`** `/ -.000` |
| Static Hetero + V-Rot (`B2`, raw) | `3.547` | `-.175` | `-.175` | `+.068` | `-.043` | `-.042` | `+1.345 / +.005` |
| Static Hetero, No V-Rot (`C2`, raw / +vm) | `3.470 / 3.485` | `-.087 / -.104` | `-.087 / -.055` | `+.060 / +.093` | `-.022 / -.057` | `-.022 / +.023` | `+.624 / +.002 / +.000` |
| Role-Split + V-Rot (`s0`) | `3.489` | `-.140` | `-.140` | `+.108` | `-.006` | `-.006` | `+7.394 / +.017` |
| **Role-Split, No V-Rot** (raw / +vm) | `3.426 / 3.410` | `-.076 / -.061` | `-.076 / -.045` | `+.163 /` **`+.179`** | `+.056 /` **`+.078`** | `+.055 /` **`+.098`** | `+6.030 / +.060 /` **`+.166`** |
| **Role No-V + Sink/Consult** (raw / +vm) | `3.407 /` **`3.395`** | `-.068 / -.056` | `-.068 /` **`-.038`** | `+.146 / +.139` | `+.051 / +.052` | `+.051 / +.083` | `+7.873 / +.020 / +.056` |

- **Causal V-Phase Perturbation (`C1a`):** Holding all 12 layers' Q/K attention maps bitwise frozen inside trained `Role+V s0` (`0.0011`-nat parity), disabling Value rotation (`vrot_off_all`) degrades `1k` ID by `+1.629` nats, disabling Value rotation strictly on vault heads raises `16k` distant-bigram contrast (`+.1076 → +.1239`), and distant-key Value phase noise ($\sigma \in \{0.25, 0.50, 1.00, \pi\}$ rad) monotonically collapses `Mis−Int` from **`+.1076 → +.1062 → +.1003 → +.0704 → -.0260`**.
- **Surviving vs. Accessing vs. Benefiting Overall (`C1b` & 1-Shot `C3`):** `Role-Split No-V (+vm)` improves all-target NLL from `1k → 2k → 4k` (`3.4642 → 3.3493 → 3.3490`, remaining `+.0542` ahead of `1k` at `16k`), yet trails `2k` by `-.0606` (`+6.26%` PPL) at `16k` due to vault softmax dilution on the `80.16%` non-bigram tokens (`-.0962`; fixed-`16k` `Mask2k−16k = -.0450` vs. YaRN `-.1184`; `97.0%` of `fixed_spiral_62_2`'s `-.0639` gap was single-`bf16` drift `-.0620`). Our 1-shot FA3 virtual-sink + consult-gate run (`C3`) sets `#1` absolute LM scores (`3.441` `5M` FW beating wall-clock Extended RoPE `3.455`, `57.80` WT-103, `125.9` LAMBADA, `3.439` `16k` Q4) and trims fixed-`16k` interference `16.7%` (`-.0450 → -.0375`), while stopping after 1 shot per `PREREG_V066_CLOSURE.md` because `1k`-trained sink logits ($b_h \in [-0.06, +1.08]$) stay below `16k` $\mathrm{LSE} \approx 9.7$.

![Figure 3: Length-Generalizing Prose KV-Overwrite & Untouched Retention](paper/figures/fig2_long_context_kv_4096.svg)

![Figure 4: Unsupervised 12-Layer Linguistic Clock Hierarchy & Boundary Lift](paper/figures/fig3_clock_hierarchy_12layer.svg)

![Figure 5: Unprobed Zero-Shot Per-Position Cross-Entropy L(t) Across t = 1..4096](paper/figures/fig4_per_position_loss_4096.svg)

### 3.3 `1.2B` GQA Systems Scaling and Trained `127M` Mixed Prose+Code Pilot

Benchmarked on untrained `1.17B` tied-weight `16:4` GQA (`24L, d=2048, d_head=128`) on H100 80GB (`state_gated_rope/gqa_v21.py`): compiled training reaches **`0.939× / 0.951× / 0.980×`** (`T = 1k / 4k / 16k`), `CUDAGraph` `T = 1` decode reaches **`0.968× / 0.981×`** (`B = 1 / 32`), and `64k` Dekker error drops **`481×`** on scalar tail (`0.0191` vs. `9.202` nats; full `64k` FA3 output `rel_l2 = 0.026` vs. `0.945`).

On trained `127M` `8:4` GQA (`8L, d=1024, d_head=128`, `500.17M` tok/arm, `85%` `FineWeb-Edu` + `15%` `CodeSearchNet-Python`; `results/gqa127m_v22_preflight_recovered.json`), `split_ema2_linear_gqa` (`477.7k tok/s`) beats `standard_gqa_rope` on every axis simultaneously: combined `85/15` NLL `3.3729` vs. `3.4087`, `5M` FW `3.6566` vs. `3.6940`, Python All `1.7654` vs. `1.7923`, `>=12`-indent `3.151` vs. `3.251`, `WT-103` `74.26` vs. `78.20`, `LAMBADA` `14.88% / 238.8` vs. `14.15% / 283.1`, `16k` doc `Q4` `3.599 / 3.590` (`+vm`) vs. `6.091`, and `16k` frozen-clock adapted prose `79.7% / 91.4%` vs. `21.9% / 19.5%`. Setting `hk = 0` to pure NoPE without the `0.85` ruler (`split_ema2_hybrid_vault_gqa`) further improves combined NLL (`3.3668`), `WT-103` (`73.79`), `LAMBADA` (`15.64% / 231.2`), and `16k` `Q4` (`3.570`), while trading `+0.079` nats on `>=12`-indent (`3.230`).

### 3.4 Cross-Modality Validation: 8-Arm `124.8M` `kyutai/mimi` Speech Codec LM

Across 8 matched `124.8M` `8:4` GQA speech LMs (`500.17M` fresh `12.5 Hz` `kyutai/mimi` RVQ-0 tokens/arm = `4.0B` total, `seed = 0`; `MLS` + zero-shot `VoiceBank-DEMAND` + zero-probe `T = 8k` speaker resumption):

![Figure 6: Cross-Modality 8-Arm 124.8M kyutai/mimi Speech Codec Study](paper/figures/fig5_cross_modality_audio_124m.svg)

- **Audio-calibrated `split_ema2_linear_audio` (Arm 6):** `#1` ID MLS Test (`3.737` vs. `3.774` RoPE, `3.779` causal `CD-RoPE`, `3.755` FoX), `#1` `16k` (`21.8`-min) extrapolation (`3.765` vs. `4.195` RoPE / `4.208` `CD-RoPE`), and `#1` **absolute** NLL across `5/5` OOD `VoiceBank` regimes (`4.2649` noisy pause vs. `4.3555` FoX, `4.5836` RoPE; note FoX has a slightly smaller *relative* clean→noisy increase `+0.4905` vs. `+0.5273` Arm 6 and `+0.6399` RoPE).
- **Exact Vault-Clock Component Decomposition (`clean_1.0x → noisy_pause2s`, `+2,248` inserted noisy pause frames, `1.451×` raw frames):** Pause-frame ticks rise `+210.90` (`182.68 → 393.58` = `0.094` ticks/frame = **`90.6%` per-frame suppression** vs. RoPE's `1.0`, `3.5×` slower than speech's `0.332` ticks/frame; clean pauses: `0.061` = `93.9%` suppression), while speech-frame ticks drop `-196.83` (`1,405.90 → 1,209.07`, offsetting `93.3%` of added pause ticks), yielding a `+14.07` net change (`1,588.58 → 1,602.65` = **`1.009×` net vault clock** vs. `4.604×` FoX blowup). We characterize this behavior conservatively as **learned temporal normalization and pause-rate suppression** rather than pure semantic time (which would require independently varying meaning, speaking rate, silence, and SNR).
- **Pure-NoPE Vault `hk = 0` (Arm 8):** Consistent with `B3-min` in text (§3.2), removing phase rotation on vault group `hk = 0` recovers **`20×–23×` `T = 8k` speaker-resumption gain** (`+0.0020` raw, `77%` win / `+0.0023` `+vm`, `71%` win vs. `+0.0001` Arm 6) while beating FoX across all ID, OOD, and `16k` metrics.

---

## 4. Related Work

- **Closest Concurrent 2026 Works (`GAPE` & `Godavarti`):** `GAPE` (Ali et al., `arXiv:2605.10414`) packs rank-2 fixed-index $i/T, j/T$ gating biases into 2 reserved FlashAttention coordinates; we drive both phase and damping from streaming prefix clocks without any $T$ denominator, upgrade to 14-bit Dekker splitting (mapping 2-ch key-only vs. 4-ch centered behavior live on H100 FA3), and validate speech codecs. `Godavarti` (`arXiv:2606.24975`) analyzes accumulated $SO(2)$ Q/K/V rotations and proves a lower bound requiring explicit far-mass control; we provide a constructive FlashAttention-native realization (Dekker damping + Proposition-2 role-split vaults) and confirm empirically that Value-side decoherence harms `16×` recall unless removed on vault heads.
- **Positional & Recurrence Families:** Fixed encodings (RoPE, ALiBi, xPos, YaRN, PoPE) advance deterministically; NoPE is unified inside our vault group; CoPE requires $O(T^2)$ position matrices; DAPE and Selective RoPE are queued head-to-head controls for `350M` (`SCALING_PLAN_ADDENDUM_V062.md`); causal CD-RoPE collapses at `16k` speech (`4.208`); FoX/FiX forfeit bandpass recall (`7.2%`), erase untouched `16k` facts (`7.0%`), and blow up `4.60×` on noisy pauses; fixed-clock Value rotation (RoVE) does not solve variable-dwell tracking; Differential Transformer uses `2×` SDPA passes; GateLoop/Gated DeltaNet compress history to fixed rank; PaTH requires custom Householder kernels; MLA's decoupled RoPE slice accepts our Dekker channels directly.

---

## 5. Limitations, Scope Boundaries, and Pre-Registered Scaling Plan

| Boundary | Current Evidence | Resolution in `350M / 1.2B` Plan |
|---|---|---|
| **Scale & Compute Efficiency** | Trained text caps at `124M–127M` (`~0.2×` Chinchilla); `1.2B` is untrained-weight benchmark. `124M` EMA runs at `0.887×` (missing Gate B4 `≥0.90×`); `+15.3%` wall-clock RoPE (`3.455`) ties base EMA (`3.456`) on `5M` ID NLL (trails `Role+V` `3.450` and `Role Q/K+Sink/Consult` `3.441`), and Static Hetero-Clock captures `87.1%` (`+V`, val-cal) or `61.9%` (Q/K, train-cal) of `1k` ID gain. | Chinchilla `~24 tok/param` (`350M × 8B`, `1.2B × 28B`, `T_train = 4096`, `0.95–0.98×` GQA parity) vs. equal wall-clock RoPE, train-calibrated `static_hetero_qk_gqa`, GAPE, DAPE, Selective RoPE (`SCALING_PLAN_ADDENDUM_V062/V064/V066.md`). |
| **All-Target Long-Context Benefit & Dilution** | At `16k` (`16× T_train`), `Role Q/K (+vm)` improves all-target NLL through `4k` (`3.3490`) and beats `1k` (`+.054`), yet trails `2k` by `-.061` (`+6.3%` PPL; `Mask2k -.045`) because Remark 1 dilution hurts the `80.2%` non-bigram tokens (`-.096`). Single-shot `C3` trims fixed-`16k` interference `16.7%` without flipping `16k vs 2k` positive. | Make **all-target `4k–64k` net context benefit** (vs. truncated and position-matched local masks) and counterfactual distant-fact recall co-primary endpoints alongside zero-shot **RULER** and **LongBench** at `T_train = 4096`. |
| **Selection, Sample Size, & Provenance** | Role-split was synthesized after inspecting exploratory arms on the shared `5M` val shard (`n = 3` seeds, `df = 2` on `Role+V`; `C2/B3-min/C3` are single-seed). `FineWeb-Edu` was not deduplicated against WT-103/LAMBADA. Checkpoint-reload evaluations for wall-clock RoPE (`v0.6.3`) and `C3` (`v0.6.6`) are documented verbatim in `MANIFEST_V064/V066_ADDENDUM.md`. | Single locked architecture selected on validation, reported once on a strictly untouched held-out test shard (`10M` FW + `5M` Python) with `≥3` seeds across all factorial cells and Holm–Bonferroni correction. |
| **Task-Adapted Probe vs. Zero-Shot Retrieval** | The 400-step `1k → 16k` probe updates `99.45%` of weights (upstream embeddings can still shift clock trajectories; `±15–40 pp` variance). Unadapted `B1a` bigrams (`+.179`) and `C1c` counterfactual distant facts (`+.166`, $p = 4.1\times 10^{-11}$) establish spontaneous `16k` access at `124M`. | Evaluate unprobed zero-shot **RULER (`4k–64k`)** and **LongBench** alongside unadapted distant-prefix / counterfactual tests and HellaSwag/ARC/PIQA. |
| **Value Rotation & Dekker Channels** | Value rotation aids short-horizon binding (`+13–54 pp` synthetic, `+1.63` nats `C1a` ID reliance) but causes OOD `16k` phase decoherence (`C1a`); 2-ch key-only Dekker matches 4-ch up to $\lambda C_T \le 25\text{k}$ at equal 124 content width (trained `126+2` prospective). | Adopt **group-selective Value rotation** (OFF on vault `hk = 0`, ON on `hk ≥ 1`) and benchmark trained 2-ch key-only (`126+2`) vs. 4-ch centered (`124+4`) Dekker. |
| **Retrofit, Eviction, & Geometry Scope** | `OLMo-2-1B` low-budget surgery hits RoPE Lock-In (Appendix D); opt-in 1D Jacobian passes Gate `J1` while absolute-threshold eviction fails Gates `J2/J3` (Appendix E). TPU harness `train_jax_tpu_scale.py` is CPU/`interpret=True`-verified with no TPU training runs logged yet. | Train from scratch; keep `enable_jacobian=False` by default. Non-Abelian ($SO(3)$) state tracking and coupled `2D+T` video streams are developed in companion work. |

---

## Appendices (Summary — Complete Proofs & Full Tables in [`paper/state_gated_rope.pdf`](paper/state_gated_rope.pdf))

- **Appendix A (14-Bit Dekker Proof & Live H100 `FLASH_ATTENTION` 2-ch vs. 4-ch Table A1):** Proof of $|\Delta\text{logit}| \le 2^{-15}\lambda_k C_{T,k}$ plus full $\lambda C_T \in [10, 2.5\times 10^5]$ fwd/bwd and live `64k` comparison (`results/v064_dekker_2ch_vs_4ch_h100.json`).
- **Appendix B (Propositions 1 & 2):** Proof of homogeneous-prefix symmetry + smooth-norm $\delta = 10^{-3}$ residual tick (`~5e-7`) and proof of Proposition 2's uniform far-mass tail bound $\sum_{n\le m-L}\alpha_{mn} \le e^{2B} e^{-\lambda\varepsilon L}/(1-e^{-\lambda\varepsilon})$.
- **Appendix C (Full 16-Arm `124M` Lookup Archive & Extended `4k/8k/16k` Table):** Maps every human-readable ladder name to its exact `bpe_124m.py` code arm (`results/v066_*.json`, `results/v064_*.json`, `results/reviewer2_v04_closure_124m.json`, `results/decisive_closure_124m.json`).
- **Appendix D (`OLMo-2-0425-1B` Post-Training Retrofit Boundary & Zero-Shock $\sigma_{\text{logit}}$ Carving):** `1,074×` lower step-0 carving shock vs. DroPE (`+0.0034` nats; `194×`/`294×` on `Qwen3-VL-4B`) and `25M`-token RoPE Lock-In proof (`C16k/T = 0.9625`).
- **Appendix E (Opt-In 1D Change-of-Variables Jacobian Measure & Physical KV-Eviction Boundary):** Gate `J1` PASS on `127M` Text+Code (`3.3702`, `16.53%` LAMBADA) and Speech Arm 9 (`3.7635` `16k`, `3.861` onset); absolute-threshold Gates `J2/J3` FAILED; softmax shift-invariance relative-threshold diagnostic (`3.08×–3.35×` fixed-$\tau_{\text{rel}}$, `1.50×` matched-budget shift drop on `VB noisy+2s` vs. Sink+Window on dense prose).

---

## Acknowledgments & AI Assistance Disclosure

The author conceived the research program, hypotheses, experimental design, and pre-registered falsification criteria, and takes full responsibility for all claims, proofs, code, and citations in this work. Large language model assistants (Google Gemini, OpenAI ChatGPT, and DeepSeek) were used during development for software engineering and Triton/PyTorch implementation assistance, ablation brainstorming, adversarial pre-submission auditing, and prose/LaTeX editing. All mathematical identities, unit tests, GPU experiment logs, figures, and bibliography entries were independently executed and verified against primary sources and committed raw artifacts.
