# Helical State-Gated Rotary Position Embeddings: Event-Driven Phase Transport Inside Unmodified FlashAttention

**Peter Wei**  
`https://github.com/metanoetes/state-gated-rope` · `peterwei.org`

---

## Abstract

Rotary Position Embeddings (RoPE) advance positional phase by a fixed token-index increment ($\Phi_{m,j} = m\theta_j$) and leave Value vectors unrotated. While effective within short training windows, fixed index counting assigns identical geometric distance to redundant spans and dense state transitions, degrades beyond $T_{\text{train}}$, and restricts softmax aggregation to positive convex combinations that cannot actively cancel superseded states. We introduce **Helical State-Gated RoPE**, which replaces fixed token counting with a causal exponential-moving-average (EMA) cosine-novelty clock ($g_{t,h} = \tanh(\kappa_h(1 - \cos(u_{t,h}, S_{t-1,h})))$), extends relative phase rotation to Values ($o_m = R(+\Phi_m)\sum_{n \le m}\alpha_{m,n} R(-\Phi_n)v_n$), and embeds two non-rotary helical damping coordinates (`[-λ_h C_m s, s]` on Queries and `[s, λ_h C_n s]` on Keys) directly inside unmodified `d_head = 64` FlashAttention-3. Because the EMA recurrence is linear and associative, pretraining compiles into a two-level TensorCore parallel chunk scan in $O(T)$ memory, while autoregressive decoding maintains an $O(1)$ (`33`-float per head) recurrent prefix state with immutable KV-cache entries.

Across **81 parameter-matched synthetic Transformers** (`9` factorial arms $\times$ `3` benchmarks $\times$ `3` seeds) and **`6.0B` `FineWeb-Edu` tokens across twelve 12-layer / `123.59M`-parameter GPT-2 BPE runs on NVIDIA H100s** (`3` seeds, strictly parameter-matched by reducing MLP width $d_{\text{ff}}$ from `3072` to `2880`), we establish five findings: (1) Value rotation yields zero out-of-distribution gain on fixed RoPE, yet interacts super-additively with the stateful novelty clock—reaching `99.2% ± 0.2%` OOD bandpass semantic-offset recall across variable `1..12` dwell lengths versus `1.9%` for RoPE and `7.2%` for scalar forget gates (`FoX`) driven by the exact same clock; (2) at `124M` `FineWeb-Edu` scale (`500M` tokens/run), Helical State-Gated RoPE improves held-out validation loss across `3/3` seeds (`3.4530 ± 0.0016` vs. `3.4861 ± 0.0034` nats; `PPL 31.59` vs. `32.66`, `~1.29×` token efficiency), outperforming stateless unary gating (`3.4847`), `FoX`-style scalar decay (`3.5000`), and a constant-clock `VO-RoPE + fixed helix` control (`fixed_spiral_62_2`, $g_t \equiv 1$, `3.4674` at full $d_{\text{ff}} = 3072$), while transferring zero-shot to `WikiText-103` (`-0.0548` nats, `PPL 58.73` vs. `62.04`) and `LAMBADA` (`PPL 137.98` vs. `164.55`); (3) trained strictly at $T = 1024$ and evaluated zero-shot out to **$T = 4096$ (`4×`), $T = 8192$ (`8×`), and $T = 16,384$ (`16×`)** with **zero** fine-tuning or frequency rescaling, pure unprobed language-modeling cross-entropy stays flat all the way to $16\text{k}$ (`3.3910` nats / `PPL 29.7` at $12\text{k}..16\text{k}$ stream; `3.397` nats on `16k+` single documents), beating `standard_rope` (`PPL 789`), `NTK-RoPE` (`PPL 359`), and `YaRN` (`3.5678` stream / `3.607` single-doc) in every quarter; (4) at $T = 4096$, `v2_spiral_62_2` reaches `85.3% ± 2.3%` on overwritten keys and `89.7% ± 6.1%` on untouched early keys (`96.1%` `s0`) vs. `13.7% / 19.1%` for RoPE, `55.9% / 22.7%` for `FoX`, and `90.6% / 8.2%` for constant-clock `fixed_spiral_62_2` (whose blind per-token decay stabilizes local OOD perplexity only by erasing untouched early facts); and (5) across all `36/36` trained layers, unsupervised clocks organize into a `~4×` multi-rate linguistic hierarchy firing `1.52×–1.73×` harder on clause boundaries at **`0.89×–0.90×` native Hopper cuDNN FlashAttention-3 training throughput** (`17.7k tok/s` CUDA-Graphed `B=32` `T=1` KV-cached H100 decoding)—reaching target perplexity faster in raw H100 GPU seconds.

---

## 1. Introduction

Positional geometry in autoregressive Transformers faces a fundamental tension between **hardware efficiency**, **long-horizon retention**, and **state-transition tracking**. Standard Rotary Position Embeddings (RoPE; Su et al., 2024) rotate Query and Key feature pairs by deterministic multiples of token index $m$:

$$\langle R(m\theta_j) q_{m,j},\; R(n\theta_j) k_{n,j} \rangle = \langle q_{m,j},\; R((n - m)\theta_j) k_{n,j} \rangle.$$

Because $m\theta_j$ depends only on token index, keys can be rotated once at write time into an immutable KV cache, and causal self-attention executes inside fused SRAM kernels (FlashAttention-2/3; Dao, 2023; Shah et al., 2024) at `>90%` hardware utilization. Yet index-metronome phase introduces three structural limitations:

1. **Dwell-time blindness and context dilution:** Every BPE subword advances $\Phi_{m,j}$ by $\theta_j$ regardless of information content. Repetitive log output, boilerplate clauses, and low-novelty subword continuations consume rotary phase horizon at the same rate as genuine semantic transitions, driving rapid phase breakdown once $T > T_{\text{train}}$.
2. **Strictly positive Value aggregation:** Standard attention rotates Queries and Keys while leaving Values unrotated ($o_m = \sum_{n \le m} \alpha_{m,n} v_n$, $\alpha_{m,n} > 0$). When an in-context state is overwritten (e.g., key $k$ updated from $v_{\text{old}}$ to $v_{\text{new}}$), older occurrences can only be attenuated via smaller $\alpha_{m,n}$, never subtracted via opposing phase.
3. **The circular-versus-monotonic dilemma:** Data-dependent scalar forget gates such as Forgetting Transformer (`FoX`; Lin et al., 2025) replace rotary waves with monotonic exponential decay $\exp(-\sum_{t=n+1}^m \gamma_t)$. While exponential damping eliminates $2\pi$ phase wrap-around, its kernel is strictly monotonic—incapable of peaking at interior event offsets ("retrieve the state from $k = 6$ transitions ago") and prone to erasing untouched facts written thousands of tokens earlier. Conversely, query-conditioned contextual counting (`CoPE`; Golovneva et al., 2024) requires $O(T^2)$ query-dependent position matrices incompatible with standard FlashAttention and immutable KV caches.

We resolve all three limitations simultaneously without leaving unmodified `is_causal=True` FlashAttention. **Helical State-Gated RoPE** drives per-head phase accumulation $C_{m,h} = \sum_{t \le m} g_{t,h}$ from cosine novelty against a causal linear EMA of normalized head projections, conjugates the attention operator by Value rotations $R(+\Phi_m)\sum_{n \le m}\alpha_{m,n} R(-\Phi_n)v_n$, and lifts circular rotations onto a damped complex helix $\exp((-\lambda_h + i\theta_j)(C_{m,h} - C_{n,h}))$ via a rank-2 inner-product identity occupying just 2 of 64 Q/K head channels.

![Figure 1: 124M FineWeb-Edu Pretraining Loss & Validation Perplexity](paper/figures/fig1_fineweb_124m_loss.svg)

---

## 2. Method: Helical State-Gated RoPE

### 2.1 Causal EMA Cosine-Novelty Semantic Clock

Let $x_t \in \mathbb{R}^{d_{\text{model}}}$ denote the pre-norm residual input at token $t \in \{1, \dots, T\}$. For each attention head $h \in \{1, \dots, H\}$, a lightweight linear projection $W_u^{(h)} \in \mathbb{R}^{d_g \times d_{\text{model}}}$ ($d_g = 32$ at $d_{\text{model}} = 768$) maps $x_t$ to an $L_2$-normalized semantic probe vector $u_{t,h} = W_u^{(h)} x_t / \|W_u^{(h)} x_t\|_2$. Each head maintains a causal exponential moving average with learnable decay $\gamma_h \in (0, \gamma_{\max})$ ($\gamma_{\max} = 0.92$):

$$S_{0,h} = \mathbf{0}, \qquad S_{t,h} = \gamma_h S_{t-1,h} + (1 - \gamma_h) u_{t,h}.$$

Notice that $g_{t,h}$ compares the incoming token $u_{t,h}$ strictly against the *prior* summary $S_{t-1,h}$:

$$\nu_{t,h} = \operatorname{clip}\!\left(1 - \frac{\langle u_{t,h}, S_{t-1,h} \rangle}{\|S_{t-1,h}\|_2 + \epsilon},\; 0,\; 2\right), \qquad g_{t,h} = \tanh(\kappa_h \nu_{t,h}) \in [0, 1),$$

where $\kappa_h = \operatorname{softplus}(\alpha_h) > 0$ is a learnable per-head sensitivity. Unlike a memoryless unary gate $g_{t,h} = \sigma(w_h^\top x_t + b_h)$, which assigns identical high ticks to every repetition of a frequent content word, $1 - \cos(u_{t,h}, S_{t-1,h}) \to 0$ whenever incoming tokens echo recent context, pausing the semantic odometer:

$$C_{m,h} = \sum_{t=1}^{m} g_{t,h}, \qquad \Phi_{m,h,j} = C_{m,h}\, \theta_j, \qquad \theta_j = B^{-2j / d_{\text{head}}}.$$

### 2.2 Orthogonal Value Phase Transport Around FlashAttention

Rotating Value vectors $v_{n,h} \in \mathbb{R}^{d_{\text{head}}}$ by inverse prefix phase $-\Phi_{n,h}$ prior to attention and rotating the aggregated output by $+\Phi_{m,h}$ yields an exact relative-phase transport operator:

$$o_{m,h} = R(+\Phi_{m,h}) \sum_{n \le m} \alpha_{m,n,h}\, R(-\Phi_{n,h}) v_{n,h} = \sum_{n \le m} \alpha_{m,n,h}\, R(\Phi_{m,h} - \Phi_{n,h}) v_{n,h},$$

where $R(\Phi) = \bigoplus_{j=0}^{d_{\text{head}}/2 - 1} R_2(\Phi_j)$ is block-diagonal $SO(2)^{d_{\text{head}}/2}$. This factorization has two critical consequences:
1. **Destructive cancellation of overwritten bindings:** On frequency planes where $\theta_j (C_{m,h} - C_{n_{\text{stale}},h}) \approx \pi$, $R_2(\pi) = -I_2$ inverts the sign of stale value contributions even though $\alpha_{m,n,h} > 0$.
2. **Immutable KV-cache prefix invariance & GQA compatibility:** Both $R(\Phi_{n,h}) k_{n,h}$ and $R(-\Phi_{n,h}) v_{n,h}$ depend exclusively on causal prefix clock $C_{n,h}$. Once token $n$ is processed, its cached Key and Value entries never require retroactive modification—preserving full compatibility with paged KV caching and prefix sharing (Kwon et al., 2023) at an overhead of $d_g + 1 = 33$ floats per head per sequence. Under Grouped-Query Attention (GQA), sharing $(C_{n,g}, \lambda_g)$ across Query heads in each KV group $g$ preserves compact shared KV caches while reducing gate projection parameters by the GQA ratio.

### 2.3 Exact 2-Channel Helical Embedding at Native `d_head = 64` (`v2_spiral_62_2`)

Pure planar rotations are $2\pi$-periodic on every frequency plane: over very long novel horizons ($C_{m,h} - C_{n,h} > 2\pi / \theta_{\min}$), multi-lap aliasing causes distant keys to re-align in phase with recent queries. Conversely, allocating an explicit $T \times T$ decay mask $-\lambda_h (C_{m,h} - C_{n,h})$ forces PyTorch `scaled_dot_product_attention` off hardware FlashAttention paths onto $O(T^2)$-memory fallbacks.

We embed exact $-\lambda_h (C_{m,h} - C_{n,h})$ helical damping ($\lambda_h = \operatorname{softplus}(\eta_h) > 0$) inside **unmodified `is_causal=True` FlashAttention (`attn_mask=None`)** via a rank-2 asymmetrical coordinate pair. In our promoted **`v2_spiral_62_2`** formulation ($d_{\text{head}} = 64$), Queries and Keys allocate $31$ planar rotary pairs (channels $0 \dots 61$, scaled on $Q$ by $\sqrt{64/62}$) and place two non-rotary clock coordinates in channels $62, 63$ with $s = d_{\text{head}}^{1/4} = \sqrt{8}$:

$$\tilde{q}_{m,h} = \Big[\sqrt{\tfrac{64}{62}}\, R_{0:30}(\Phi_{m,h}) q_{m,h,0:62},\;\; -\lambda_h C_{m,h} s,\;\; s\Big] \in \mathbb{R}^{64},$$

$$\tilde{k}_{n,h} = \Big[R_{0:30}(\Phi_{n,h}) k_{n,h,0:62},\;\; s,\;\; +\lambda_h C_{n,h} s\Big] \in \mathbb{R}^{64}.$$

Because $s^2 / \sqrt{d_{\text{head}}} = \sqrt{d_{\text{head}}} / \sqrt{d_{\text{head}}} = 1$, standard scaled dot-product attention computes:

$$\frac{\langle \tilde{q}_{m,h}, \tilde{k}_{n,h} \rangle}{\sqrt{64}} = \frac{\langle R_{0:30}(\Phi_{m,h}) q_{m,h,0:62},\; R_{0:30}(\Phi_{n,h}) k_{n,h,0:62} \rangle}{\sqrt{62}} - \lambda_h (C_{m,h} - C_{n,h}).$$

Crucially, because Value vectors never dot-product with Queries or Keys inside $\operatorname{softmax}(\tilde{Q}\tilde{K}^\top / \sqrt{64})\tilde{V}$, **$\tilde{V}$ retains all 64 phase-rotated value channels ($32$ rotary pairs)** without zero-padding. Keeping $(\tilde{Q}, \tilde{K}, \tilde{V})$ at exact $d_{\text{head}} = 64$ (rather than zero-padding $64 + 2 \to 80$ as in `v2_spiral_qkv`) keeps execution on NVIDIA Hopper cuDNN 9 FlashAttention-3's native `wgmma` power-of-two fast path.

---

## 3. Hardware-Efficient Parallel Scans & Fused Triton Kernels

1. **Two-Level TensorCore Block-Chunked EMA Scan (`O(T)` memory, zero Python loops):**
   Partitioning sequence length $T$ into chunks of $C = 128$ tokens decomposes $S_{t-1,h}$ into (i) a `bf16` TensorCore $1 \times C$ intra-chunk end-state GEMM, (ii) an exact `fp32` $(T/C) \times (T/C)$ inter-chunk boundary scan ($8 \times 8$ at $T = 1024$, $32 \times 32$ at $T = 4096$), and (iii) a `bf16` TensorCore $C \times C$ strict-lower intra-chunk GEMM. At $T = 4096$ on H100, this parallel two-level GEMM scan runs `3.65×` faster end-to-end than sequential per-timestep scan loops.
2. **Single-Pass In-Register Rotary & Transpose Triton Custom Ops:**
   Materializing data-dependent $(B, H, T, 32)$ `cos` and `sin` tensors in HBM across 4 rotary passes incurs `~11.5 GB` of memory traffic per training step at $124\text{M}$ scale. We register two `@triton.jit` custom PyTorch operators (`sgr::fused_qkv_62_2` and `sgr::fused_out_rotary_btd`) compatible with `torch.compile` without graph breaks. Each thread block loads scalar $C_{b,h,t}$ (`1.5 MB` total, L2-resident), computes `tl.cos` and `tl.sin` directly in SFU registers, fuses layout transposition with `62+2` helical Q/K assembly and 64-channel inverse V rotation before SDPA, and fuses forward output rotation with $(B, H, T, D) \to (B, T, H \cdot D)$ transposition after SDPA.

---

## 4. Synthetic `2×2` Factorial Dissection (`81` Parameter-Matched Models)

Prior to scaling, we pre-registered and trained **81 2-layer causal Transformers** (`82,880–82,912` parameters, `<0.04%` spread; `9` arms $\times$ `3` benchmarks $\times$ `3` seeds `0, 1, 2`; `2,000` AdamW steps; $N_{\text{eval}} = 1,024$ per split) across three diagnostic tasks:
- **Variable-Filler Multi-Query Associative Recall (`MQAR`):** Trained at $L = 48$ and tested up to $L = 384$ (`6.1×`) under repeated single-token filler (`rep`), unseen alternating 2-token loops (`motif2`, $A B A B$), and dense novel random distractors (`nonrep`).
- **Key–Value Overwrite & Long-Horizon Retention (`KV-Overwrite`):** Multi-key state streams with sequential overwrites ($U = 8$ ID, $U = 24$ OOD), evaluating both latest-value accuracy on *overwritten* keys (plus stale-value error rate) and long-range retention on *untouched* keys.
- **Bandpass Semantic-Offset Recall (`Semantic-Offset`):** Piecewise-constant token streams where each symbol stutters for a random dwell $r \sim \operatorname{Uniform}[1, 5]$ (ID) or $[1, 12]$ (OOD), querying the symbol from exactly $k \in \{4, 6, 8\}$ *distinct transitions* earlier.

| Condition (`mean ± std`, 3 seeds, `~82.9k` params) | `standard_rope` | `standard_rope_qkv` | `unary_gated_qk` | `scalar_forget` (FoX) | `state_gated_qkv` (`v1`) | **`v2_spiral_qkv`** |
|---|---:|---:|---:|---:|---:|---:|
| **MQAR** OOD `rep_L256` | `0.179 ± 0.028` | `0.157 ± 0.008` | `0.452 ± 0.185` | `0.861 ± 0.001` | `0.879 ± 0.055` | **`0.933 ± 0.007`** |
| **MQAR** OOD `rep_L384` (`6.1×`) | `0.061 ± 0.023` | `0.057 ± 0.009` | `0.255 ± 0.168` | `0.824 ± 0.011` | `0.784 ± 0.141` | **`0.915 ± 0.002`** |
| **MQAR** OOD `motif2_L256` (`A B A B`) | `0.183 ± 0.024` | `0.162 ± 0.019` | `0.538 ± 0.167` | `0.931 ± 0.003` | `0.417 ± 0.085` | **`0.941 ± 0.003`** |
| **MQAR** OOD `nonrep_L256` (`4×` novel) | `0.210 ± 0.021` | `0.188 ± 0.016` | `0.752 ± 0.135` | `0.949 ± 0.004` | `0.262 ± 0.145` | **`0.958 ± 0.002`** |
| **Overwrite** ID `rep` Acc (Stale Err ↓) | `0.905` (`0.055`) | `0.888` (`0.065`) | `0.908` (`0.053`) | `0.821` (`0.117`) | `0.927` (`0.027`) | **`0.931`** (**`0.032`**) |
| **Overwrite** OOD `rep_L256` Over / Untouch | `0.177 / 0.018` | `0.238 / 0.011` | `0.494 / 0.439` | `0.693 / 0.787` | `0.579 / 0.748` | **`0.816 / 0.842`** |
| **Overwrite** OOD `U=24 nonrep` Acc (Stale ↓) | `0.758` (`0.127`) | `0.662` (`0.139`) | `0.842` (`0.098`) | `0.858` (`0.085`) | `0.571` (`0.345`) | **`0.865`** (**`0.084`**) |
| **Semantic-Offset** OOD `dwell12` (`k∈{4,6,8}`) | `0.019 ± 0.003` | `0.023 ± 0.008` | `0.019 ± 0.004` | `0.072 ± 0.008` | **`0.994 ± 0.003`** | **`0.992 ± 0.002`** |

The `9`-arm ablation isolates three sharp causal effects:
1. **`Semantic Clock × Value Rotation` Synergy:** Value rotation on fixed RoPE (`standard_rope_qkv`) slightly *hurts* OOD generalization (`0.157` vs. `0.179`), yet boosts `state_gated_qk -> state_gated_qkv` by `+10.7 pp` to `+28.5 pp` across `rep_L256`, `rep_L384`, and `U=24` overwrite.
2. **Bandpass Wave Tuning vs. Monotonic Forgetting:** Driven by the *exact same* `EMANoveltyGate`, `scalar_forget` (`FoX` control) collapses to `7.2%` on interior semantic offsets $k \in \{4, 6, 8\}$ because $\exp(-\lambda \Delta C)$ is strictly monotonic, whereas helical waves achieve `99.2%` while cutting ID stale-overwrite errors `3.7×` (`3.2%` vs. `11.7%`).
3. **Eliminating $2\pi$ Multi-Lap Wrap-Around:** Pure circular `state_gated_qkv` (`v1`) suffers `34.5%` stale-value errors at `U=24` novel horizons due to $2\pi$ phase aliasing; adding the 2 helical channels (`v2_spiral_qkv`) drops stale errors to `8.4%` (`86.5%` accuracy) without requiring an $O(d_g^2)$ Gram outer-product subspace gate.

---

## 5. 12-Layer / 124M `FineWeb-Edu` Scale-Up (`6.0B` Tokens Across 12 H100 Runs)

### 5.1 Experimental Setup

We trained twelve `12`-layer GPT-2-scale BPE Transformers (`tiktoken` `gpt2` padded to $V = 50,304$, $d_{\text{model}} = 768$, $H = 12$, $d_{\text{head}} = 64$, weight-tied token/LM-head embeddings, `RMSNorm`, GELU MLP, `bf16` mixed precision) on `HuggingFaceFW/fineweb-edu` (`sample-10BT`) at $T_{\text{train}} = 1024$, global batch size $65,536$ tokens/step (`7,630` steps = **`500.0M` tokens/run**), AdamW ($\text{lr } 6\times 10^{-4} \to 6\times 10^{-5}$ cosine schedule, `200`-step warmup, weight decay `0.1`). To enforce strict parameter parity (`123,587,328 – 123,587,760` parameters, `<0.00035%` spread), EMA-gated arms reduce MLP hidden width from $d_{\text{ff}} = 3072$ to $d_{\text{ff}} = 2880$ (`-192` units per layer).

Language modeling perplexity (`Gate B1`), 12-layer clock diagnostics (`Gate B3`), and H100 throughput (`Gate B4`) are evaluated on the **pure pretrained model** across a disjoint `5M`-token `FineWeb-Edu` validation shard. All arms then receive an identical `400`-step mixed format-alignment probe ($T \le 1024$ only) before zero-shot multi-key KV-overwrite evaluation at $T \in \{1024, 2048, 4096\}$ (`8` keys, `12` overwrites at $T \le 2048$, `20` overwrites at $T = 4096$) embedded in held-out `FineWeb-Edu` paragraphs (`prose`) and repeated 6-token corpus clauses (`boilerplate`).

![Figure 2: Zero-Shot Real-Prose Long-Context KV-Overwrite & Untouched Retention](paper/figures/fig2_long_context_kv_4096.svg)

### 5.2 Results: Perplexity, `4×` Extrapolation, Throughput, and Clock Hierarchy

1. **Outright Pretraining Perplexity & Wall-Clock Gain (`Gate B1` & `Gate B4`):**
   Despite forfeiting `6.25%` of MLP width for strict parameter matching, `v2_spiral_62_2` achieves **`3.4530 ± 0.0016` nats (`PPL 31.59 ± 0.05`)** across `3` seeds versus **`3.4861 ± 0.0034` nats (`PPL 32.66 ± 0.11`)** for `standard_rope` (**paired `Δ = -0.0332 ± 0.0048` nats**, `v2_spiral_qkv` `s0 = 3.4494`), while stateless `unary_gated_qk` (`3.4847`) and `flash_scalar_forget` (`3.5000`) yield no improvement. At **`440.7k tok/s` (`0.887×` `standard_rope`) at $T = 1024$** and **`359.1k–359.9k tok/s` (`0.896×–0.901×`) at $T = 4096$**, `v2_spiral_62_2`'s `~1.29×` token-efficiency advantage overcompensates its `~11%` per-step overhead—achieving lower training loss at `650s` (`250M` tokens: `3.5710 ± 0.0164`) than `standard_rope` at `659s` (`300M` tokens: `3.5988 ± 0.0156`) across `3/3` seeds.
2. **Zero-Shot `4×` Context Extrapolation Without Forgetting Early Facts (`Gate B2`):**
   While all arms master $T = 1024$ (`96%–99.9%`), `standard_rope` collapses at $T = 2048$ (`24.7%` prose overwritten, `63.2%` stale-value errors) and $T = 4096$ (`13.7%` overwritten / `19.1%` untouched). `flash_scalar_forget` partially retains recent $T = 4096$ overwrites (`55.9%`) at the cost of decaying untouched early facts to `22.7%` (`17.2%` boilerplate). `v2_spiral_62_2` maintains **`85.3% ± 2.3%` overwritten and `89.7% ± 6.1%` untouched** in prose (`86.7% / 94.4%` in boilerplate; `v2_spiral_qkv`: `81.2% / 95.3%` prose) at $T = 4096$.
3. **Emergent 12-Layer Multi-Rate Linguistic Clock (`Gate B3`):**
   Across all `36/36` layers (`12` layers $\times$ `3` seeds), `0` layers suffer Metronome Collapse ($g \to 1$) or NoPE Collapse ($g \to 0$). Mean tick rate compresses `~4×` from shallow lexical layers (`L0: mean(g) = 0.583 ± 0.012`) to deep discourse layers (`L7–L10: min mean(g) = 0.143 ± 0.013`, compressing `4,096` BPE tokens into `~600` deep phase ticks inside the `1,024` training horizon) before a slight pre-readout uptick in `L11` (`0.243 ± 0.026`). Without supervision, tokens immediately following clause/line boundaries (`. , ; : \n`) trigger **`1.53×–1.73×` higher gate ticks** in `L6–L10` than intra-clause tokens.

![Figure 3: Unsupervised 12-Layer Linguistic Clock Hierarchy & Punctuation Boundary Lift](paper/figures/fig3_clock_hierarchy_12layer.svg)

### 5.3 Unprobed Zero-Shot Per-Position Language Modeling Extrapolation ($t = 1 \dots 4096$)

To verify that long-context extrapolation is an intrinsic property of the pure pretrained weights—prior to any `400`-step KV-format alignment probe ($T \le 1024$) and without NTK/YaRN frequency rescaling—we saved pure `7,630`-step (`500M`-token) `bf16` checkpoints of `standard_rope` and `v2_spiral_62_2` (`seed = 0`) immediately upon completing $T_{\text{train}} = 1024$ pretraining and measured per-position cross-entropy $L(t)$ across $t \in [1, 4096]$ on both (A) `256` held-out `FineWeb-Edu` validation windows (`1.05M` tokens) and (B) `128` contiguous single-document educational articles of length $\ge 4,097$ tokens containing zero `<|endoftext|>` resets inside the window:

| Evaluation Regime (`Pure Unprobed Pretrained Checkpoint`, $T_{\text{train}} = 1024$) | `t = 1..1024` (`1×` ID) | `t = 1025..2048` (`2×` OOD) | `t = 2049..3072` (`3×` OOD) | `t = 3073..4096` (`4×` OOD) |
|---|---:|---:|---:|---:|
| **`standard_rope`** — Validation Stream (`256 × 4096` tok) | `3.4932` (`PPL 32.9`) | `4.4962` (`PPL 89.7`) | `5.6843` (`PPL 294.2`) | `5.9661` (`PPL 390.0`) |
| **`v2_spiral_62_2`** — Validation Stream (`256 × 4096` tok) | **`3.4656` (`PPL 32.0`)** | **`3.4361` (`PPL 31.1`)** | **`3.4230` (`PPL 30.7`)** | **`3.4334` (`PPL 31.0`)** |
| **`standard_rope`** — Contiguous Single-Doc Prose (`128` docs, zero `EOT`) | `3.4924` (`PPL 32.9`) | `4.3994` (`PPL 81.4`) | `5.3622` (`PPL 213.2`) | `5.6354` (`PPL 280.2`) |
| **`v2_spiral_62_2`** — Contiguous Single-Doc Prose (`128` docs, zero `EOT`) | **`3.4601` (`PPL 31.8`)** | **`3.4783` (`PPL 32.4`)** | **`3.4899` (`PPL 32.8`)** | **`3.4656` (`PPL 32.0`)** |

Combining 2-channel helical damping $-\lambda_h \Delta C$ (which suppresses out-of-horizon phase corruption) with deep semantic clocks (`L7–L10`, $\operatorname{mean}(g) \approx 0.135\text{--}0.204$) that compress `4,096` BPE tokens onto `~550–800` deep phase ticks inside the `1,024`-tick pretraining horizon (preserving long-range access rather than relying on blind local windowing; §5.4), `v2_spiral_62_2` exhibits **true "train-short, test-long" language modeling extrapolation**: validation stream loss continues *decreasing* from `3.4656` ($1..1\text{k}$) to `3.4230` ($2\text{k}..3\text{k}$) and `3.4334` ($3\text{k}..4\text{k}$, **`12.6×` lower perplexity than `standard_rope`**), and contiguous single-document loss at $t = 3073..4096$ (`3.4656`) remains lower than `standard_rope`'s in-distribution $t = 1..1024$ loss (`3.4924`).

![Figure 4: Unprobed Zero-Shot Per-Position Cross-Entropy L(t) Across t = 1..4096](paper/figures/fig4_per_position_loss_4096.svg)

### 5.4 Component Attribution (`g_t ≡ 1` Fixed Helix), Zero-Shot Downstream NLP, `16×` (`16k`) vs. `YaRN`/`NTK`, and `T = 1` Decode

To isolate the causal contribution of the stateful EMA semantic clock at `124M` BPE scale and benchmark against inference-time frequency-scaling baselines, we trained a matched `500M`-token **`fixed_spiral_62_2`** control (`seed = 0`, $g_{t,h} \equiv 1$ constant token-index clock + Value rotation + 2-channel fixed $-\lambda_h(m - n)$ helix at full $d_{\text{ff}} = 3072$, `123,587,472` params) and audited the saved pure unprobed `500M`-token checkpoints (`standard_rope`, `fixed_spiral_62_2`, `v2_spiral_62_2`):

1. **`124M` Component Attribution, OOD Mechanism, & Zero-Shot Downstream Transfer (`LAMBADA` & `WikiText-103`):**
   On held-out `FineWeb-Edu` (`seed = 0`), `fixed_spiral_62_2` (`3.4674` nats, `PPL 32.05`, full $d_{\text{ff}} = 3072$) accounts for `44%` (`-0.0134` nats) of the gain over `standard_rope` (`3.4808`), while the **stateful EMA semantic clock** in `v2_spiral_62_2` (`3.4505`, `PPL 31.52`) contributes the larger **`56%` (`-0.0169` additional nats)** *despite* sacrificing `192` MLP hidden dims/layer ($d_{\text{ff}} = 2880$). On out-of-domain zero-shot evaluations, `fixed_spiral_62_2` yields **zero gain on OpenAI `LAMBADA`** (`17.21%` acc, target `PPL 165.38` vs. `17.89%` / `164.55` for `standard_rope`) and minimal change on `WikiText-103` test (`4.1245` vs. `4.1277` nats, `PPL 61.84` vs. `62.04`), whereas **`v2_spiral_62_2` improves `LAMBADA` to `18.34%` accuracy (`target PPL 137.98`, `-16.1%`) and improves `WikiText-103` test by `-0.0548` nats (`4.0729` nats, `PPL 58.73` vs. `62.04`)**—an even larger perplexity reduction out-of-domain than in-domain. Most strikingly, comparing `fixed_spiral_62_2` and `v2_spiral_62_2` disentangles *why* OOD perplexity stays flat: `fixed_spiral_62_2` also avoids `4k/8k/16k` local perplexity blowup (`3.385` stream / `3.432` single-doc at `16k`) because ALiBi-like $-\lambda_h(m - n)$ damping suppresses distant OOD attention weights—**but buys local stability by obliterating untouched early facts (`8.2%` prose / `10.2%` boilerplate at $T = 4096$)** as $-\lambda_h(m - n)$ ticks blindly `4,096` times. By contrast, `v2_spiral_62_2` (`s0`) retains **`96.1%` prose / `98.1%` boilerplate** untouched facts (`+87.9 pp`) alongside `84.8%` overwrites and stronger `16k` single-document perplexity (`3.397` vs. `3.432`).

2. **Extreme Zero-Shot Extrapolation (`4k`, `8k`, `16k` = `16×` $T_{\text{train}}$) vs. `NTK-RoPE` (`s = T/T_train`) and `YaRN`:**
   Evaluating unprobed $T_{\text{train}} = 1024$ checkpoints zero-shot against `standard_rope` equipped with inference-time window-scaled `NTK-RoPE` ($s = T/T_{\text{train}}$) and `YaRN` ($\beta_{\text{fast}} = 32, \beta_{\text{slow}} = 1, m_{\text{scale}} = 0.1\ln s + 1$; Peng et al., 2024):

| Horizon & Method ($T_{\text{train}} = 1024$, Unprobed `s0`) | Stream `Q1` | Stream `Q2` | Stream `Q3` | Stream `Q4` | Contiguous Single-Doc `Q1 / Q2 / Q3 / Q4` |
|---|---:|---:|---:|---:|---|
| **`T = 4,096` (`4×`)** `standard_rope` (raw / `NTK-RoPE`) | `3.497 / 3.547` | `4.485 / 3.518` | `5.653 / 3.523` | `5.924 / 4.544` | `5.633` (`Q4` raw) / `4.478` (`Q4` NTK) |
| **`T = 4,096` (`4×`)** `standard_rope + YaRN` | `3.5566` | `3.5120` | `3.4615` | `3.4731` | `3.550 / 3.562 / 3.548 / 3.510` (`128` docs) |
| **`T = 4,096` (`4×`)** **`v2_spiral_62_2` (zero rescaling)** | **`3.4693`** | **`3.4202`** | **`3.3947`** | **`3.4140`** | **`3.460 / 3.478 / 3.490 / 3.466`** (`128` docs) |
| **`T = 8,192` (`8×`)** `standard_rope + NTK-RoPE` | `3.6016` | `3.6366` | `4.3946` | `5.4728` | `3.702 / 3.720 / 4.304 / 5.195` (`50` docs) |
| **`T = 8,192` (`8×`)** `standard_rope + YaRN` | `3.5697` | `3.5554` | `3.5185` | `3.5309` | `3.668 / 3.636 / 3.602 / 3.652` (`50` docs) |
| **`T = 8,192` (`8×`)** **`v2_spiral_62_2` (zero rescaling)** | **`3.4215`** | **`3.4274`** | **`3.4115`** | **`3.4236`** | **`3.524 / 3.519 / 3.520 / 3.531`** (`50` docs) |
| **`T = 16,384` (`16×`)** `standard_rope` (raw / `NTK-RoPE`) | `4.886 / 3.768` | `6.351 / 4.122` | `6.652 / 5.527` | `6.671 / 5.884` | `6.212` (`Q4` raw) / `5.468` (`Q4` NTK, `9` docs) |
| **`T = 16,384` (`16×`)** `standard_rope + YaRN` | `3.5877` | `3.6158` | `3.6229` | `3.5678` | `3.707 / 3.728 / 3.707 / 3.607` (`9` docs) |
| **`T = 16,384` (`16×`)** **`v2_spiral_62_2` (zero rescaling)** | **`3.3767`** | **`3.4069`** | **`3.4478`** | **`3.3910`** | **`3.491 / 3.534 / 3.497 / 3.397`** (`9` docs) |

   Without knowing the target sequence length in advance or distorting short-range frequencies, `v2_spiral_62_2` remains completely flat out to **`16,384` tokens (`16×` trained horizon, `PPL 29.7` at $12\text{k}..16\text{k}$)**, outperforming zero-shot `YaRN` by **`-0.06` to `-0.09` nats at `4k`**, **`-0.11` to `-0.14` nats at `8k`**, and **`-0.18` to `-0.21` nats (`~6.5` PPL points) at `16k`**.

3. **Autoregressive `T = 1` KV-Cached Decode Latency (`CUDAGraph`) & Exact Cache Equivalence:**
   Step-by-step `T = 1` KV-cached decoding with the `33`-float/head recurrent state matches full parallel prefill to floating-point precision (`fp32` $\max|\Delta\text{logit}| = 2.29 \times 10^{-5}$). Under captured H100 `torch.cuda.CUDAGraph` replay (`1,024`-token KV cache), `fixed_spiral_62_2` matches `standard_rope` (`0.825` vs. `0.807 ms/step` at $B=1$; `24,570` vs. `24,046 tok/s`, `1.022×` at $B=32$), confirming that our fused `62+2` QKV and output Value-rotation Triton kernels add zero decode overhead; `v2_spiral_62_2` runs at `1.296 ms/step` (`771.5 tok/s`, $B=1$) and `17,664 tok/s` (`0.735×`, $B=32$), reflecting `+40 µs/layer` from unfused PyTorch elementwise EMA-gate ops at $T = 1$ (readily fusable into a single `T = 1` Triton gate kernel).

---

## 6. Related Work

- **Fixed & Scaled Positional Encodings:** RoPE (Su et al., 2024), ALiBi (Press et al., 2022), xPos (Sun et al., 2023), and YaRN (Peng et al., 2024) compute deterministic functions of token index $m - n$, remaining vulnerable to variable-dwell state drift and requiring continual fine-tuning to extend context windows.
- **Contextual & Data-Dependent Positions:** CoPE (Golovneva et al., 2024) conditions gate counts on the active query vector, incurring $O(T^2)$ pairwise position matrices incompatible with standard FlashAttention. Selective RoPE (Movahedi et al., 2026) studies input-dependent rotary angles primarily in linear-attention / SSM settings; our `unary_gated_qk` baseline isolates memoryless per-token rotary gating on softmax FlashAttention and shows it provides zero pretraining perplexity gain (`3.4847` vs. `3.4861`) and weak $T = 4096$ retention (`40.6%`).
- **Decay Gates & Value Rotations:** Forgetting Transformer (`FoX`; Lin et al., 2025) applies data-dependent scalar decay without RoPE; our `flash_scalar_forget` control drives exact scalar decay from the *same* EMA novelty gate and demonstrates that removing rotary waves degrades `FineWeb-Edu` perplexity (`3.5000`), fails interior bandpass recall (`7.2%`), and erases untouched early facts (`22.7%` at $T = 4096$). Conversely, fixed-clock Value rotation (`RoVE`; García-Castellanos et al., 2026) matches our `standard_rope_qkv` ablation, which yields zero OOD gain without a stateful semantic clock. PaTH Attention (Yang et al., 2025) accumulates data-dependent Householder reflections requiring custom blockwise kernels rather than unmodified `d_head = 64` cuDNN FlashAttention-3.

---

## 7. Discussion, Limitations, and Testable Scaling Predictions

**Limitations:** First, our real-BPE experiments are currently bounded at `124M` parameters (`500M` tokens/run, $T_{\text{train}} = 1024 \to T_{\text{eval}} = 16,384$); verifying whether the `-0.033`-nat (`~1.29×` token-efficiency) pretraining advantage holds or widens at Chinchilla-optimal `350M` (`8B` tokens) and `1.3B–7B` (`28B+` tokens, $T_{\text{train}} = 4096 \to 65,536$)—where the `d_gate = 32` gate projection shrinks from `6.25%` to `<2%` of MLP parameter budget at $d_{\text{head}} = 128$—is the decisive next scaling step. Second, while fused `d_head = 64` Triton kernels bring training throughput to `0.89×–0.90×` of `standard_rope` (winning in net wall-clock time-to-perplexity) and `fixed_spiral_62_2` confirms `1.02×` CUDA-Graphed `T = 1` decode parity, fusing the $d_g = 32$ projection into the QKV GEMM and fusing the `40 µs/layer` $T = 1$ EMA step into Triton will close the remaining `~10%` training and `~26%` $124\text{M}$ decode overhead. Third (**homogeneous-prefix symmetry**), because $S_{0,h} = \mathbf{0}$ initializes $S_{1,h} = (1-\gamma_h)u_{1,h}$ strictly parallel to $u_{1,h}$, an un-prefixed sequence beginning with $k$ identical tokens $a^k$ and **no** `<BOS>` token yields $\cos(u_{t,h}, S_{t-1,h}) = 1 \implies g_{t,h} = 0$ for $t \in [2, k]$ (empirically verified: $\max|\Delta\text{logit}| = 1.34 \times 10^{-5}$ across $a^{12}$ without `<BOS>`), preventing exact run-length counting on a pure homogeneous prefix; prepending a standard `<BOS>` token immediately breaks this symmetry ($|\Delta\text{logit}| = 0.47\text{--}2.70$ across $t = 1 \dots 12$), or one may add a tiny floor tick $g_{t,h} = \epsilon + (1-\epsilon)\tanh(\kappa_h \nu_{t,h})$ ($\epsilon \approx 10^{-2}$) whenever BOS-free character counting is required (allowing dedicated syntactic heads to retain exact run-length counting for indentation or digit runs). Fourth (**ultra-long `bf16` mantissa resolution**), beyond $T \gtrsim 32\text{k}$ where $\lambda_h C_{m,h} s > 2048$, 7-bit `bf16` ULPs coarsen; scaling to `64k–1M` contexts avoids staircase quantization via window-centered clock shifts ($C_t - \bar{C}$) or a 2-pair high/low `bf16` split (`124 + 4 = 128` at $d_{\text{head}} = 128$).

**Testable Predictions Beyond `124M`:** Because the EMA novelty odometer is modality-agnostic and dwell-invariant, three falsifiable predictions follow for larger scales: (1) reduced reasoning-trace dilution across verbose tool outputs and logs in long-horizon Chain-of-Thought trajectories; (2) stronger in-attention multi-step state tracking (variable reassignments and finite-state transitions) without requiring hybrid SSM layers; and (3) unsupervised adaptive temporal chunking on high-redundancy continuous streams such as raw bytes or audio frames.
