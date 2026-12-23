# Pre-Registration: State-Gated RoPE at 12-Layer / 124M Real-BPE Scale (`FineWeb-Edu`)

Date: 2026-12-22
Follows directly from `SUMMARY.md` (`v1`, 54 models) and `PREREG_v2.md` (`v2`, 27 models).
Target compute budget: **≤ 5.5 H100 GPU-hours (~$23.60 at Modal's $4.29/hr rate)** — fitting strictly inside **Modal's $30/month free Starter tier** with safety margin.

---

## 1. Scientific Questions (What Synthetic Benchmarks Could Not Test)

1. **Q1 — Real-BPE Language Modeling Parity/Gain (`val_loss` / `val_bpb` on FineWeb-Edu):**
   Does replacing fixed-step RoPE with State-Gated RoPE in all 12 layers of a 124M GPT-2-scale BPE Transformer (`V = 50,304`, `d_model = 768`, `n_heads = 12`, `d_head = 64`) match or improve next-token cross-entropy on real English + technical web prose—without suffering **Metronome Collapse** ($g_t \to 1$) or **Outlier/NoPE Collapse** ($g_t \to 0$)?
2. **Q2 — Real-Prose Long-Context Associative Recall & State Overwrite (`T_train = 1024 -> T_eval ∈ {1024, 2048, 4096}`):**
   When multi-key facts and key–value overwrites are embedded inside **real FineWeb BPE paragraphs** (varying from concise prose to repetitive/boilerplate distractors) rather than synthetic integer IDs, does State-Gated RoPE outperform `standard_rope`, stateless `unary_gated_qk` (*Selective RoPE* softmax baseline), and `scalar_forget` (*FoX*-style decay control)?
3. **Q3 — Emergent 12-Layer Clock Hierarchy Across Depth:**
   Across 12 Transformer blocks, do learned gate statistics ($g_{t,h}$ mean, within-sequence std, and correlation with subword continuations vs. word/clause/paragraph boundaries) organize into a multi-timescale hierarchy across depth?
4. **Q4 — Wall-Clock Hardware Efficiency on H100 FlashAttention:**
   With `D_aug` padded to a TensorCore-aligned multiple of 16 (`64 -> 80`) for `flash_spiral_sdpa` and a fused Triton forward/backward EMA prefix scan (`triton_ema_scan`), does training throughput (`tokens/sec` in `bf16`) stay within **≥ 90%** of unmodified `standard_rope` FlashAttention at `T = 1024` and `T = 4096`?

---

## 2. Four Matched 124M Arms (Plus Automatic `v2` Winner Selection)

All arms use the **exact same 12-layer pre-norm Llama/GPT-2 backbone** (`vocab_size = 50,304` padded to multiple of 64 for TensorCore matmuls, `n_layers = 12`, `d_model = 768`, `n_heads = 12`, `d_head = 64`, SwiGLU or GELU MLP parameter-matched across arms to `< 0.05%` total parameter spread around `~124.4M` parameters, tied token/LM-head embeddings, `RMSNorm`, `bf16` mixed precision):

1. **`standard_rope`**: Fixed-step RoPE ($\Phi_{m,j} = m \cdot \theta_j$, `base = 10,000`), unmodified `F.scaled_dot_product_attention(..., is_causal=True)`.
2. **`unary_gated_qk`** *(Stateless Selective-RoPE-on-Softmax control)*: Per-head stateless gate $g_{t,h} = \sigma(w_h^\top x_t + b_h)$, cumulative $\Phi_{m,h,j}$ on Q/K.
3. **`v2_spiral_qkv`**: Causal EMA cosine-novelty clock + Value rotation + TensorCore-aligned 2-channel spiral damping inside unmodified `is_causal=True` FlashAttention (`D_aug = 80`).
4. **`v2_full_qkv`** *(included if `+gram_ema` clears Gate G2 in `PREREG_v2.md`; otherwise budget goes to a 2nd seed on Arms 1–3)*: Rank-$r$ Gram subspace EMA ($d_g = 8$) + Value rotation + TensorCore-aligned spiral damping.

*(Note: Full `O(T^2)` `attn_mask` `scalar_forget` disables FlashAttention and OOMs/slows 6× at `T = 1024–4096`, whereas `flash_spiral_no_rope`—using the exact same 2-channel `is_causal=True` FlashAttention dot-product trick with $\theta_j = 0$—implements **exact FlashAttention-native `scalar_forget`** in `O(T)`! We include `flash_scalar_forget` as an optional 5th FlashAttention-native control.)*

---

## 3. Data, Optimization & Modal Free-Tier Compute Budget

- **Dataset:** `HuggingFaceFW/fineweb-edu` (`sample-10BT` streaming shard), tokenized with GPT-2 BPE (`tiktoken` `gpt2`, `50,257` tokens padded to `50,304`).
  - Disjoint cached shards stored in a persistent Modal Volume: `train.bin` (`250M` tokens) and `val.bin` (`5M` tokens), plus a held-out Python/Markdown code-and-prose evaluation slice (`val_structured.bin`, `2M` tokens).
- **Training Horizon per Arm (calibrated to fit 4 arms inside ≤ 5.0 H100 hours total):**
  - Sequence length `T_train = 1024`, global batch size `B_global = 64` (`65,536` tokens/step via microbatch `32 × 2` grad-accum steps in `bf16`).
  - Steps per arm: `S = 3,200` steps = **`209.7M` training tokens per arm** (~1.05 H100-hours per arm with `torch.compile` + FlashAttention, ~4.2–4.8 H100-hours across 4 arms = **~$18–$21** of Modal's $30 free monthly credit).
  - Optimizer: `AdamW` (`lr = 6e-4` cosine-decayed to `6e-5`, `200`-step linear warmup, `betas = (0.9, 0.95)`, `weight_decay = 0.1` on 2D weights only, `grad_clip = 1.0`).
  - Minimal fine-tune probe for natural-prose retrieval (`200` extra mixed steps: 85% FineWeb-Edu + 15% natural-prose multi-key KV-overwrite sequences at `T <= 1024`, identical across all arms) so every arm learns the natural-text query prompt format without altering language-modeling pretraining comparisons (evaluated both pre-probe and post-probe).

---

## 4. Pre-Registered Pass / Kill Criteria

1. **Gate B1 — No Perplexity Regression on Real BPE Prose:**
   `v2_spiral_qkv` (or `v2_full_qkv`) achieves FineWeb-Edu validation cross-entropy **≤ `standard_rope` + 0.015 nats** (and beats `standard_rope` outright by **≥ 0.01 nats** to claim a pretraining perplexity improvement; parity + long-context win suffices for a long-context/state-tracking claim).
2. **Gate B2 — Real-Prose Long-Context KV-Overwrite & Extrapolation (`T = 1024, 2048, 4096`):**
   On multi-key KV-overwrite embedded in real FineWeb BPE paragraphs, State-Gated RoPE beats both `standard_rope` and `unary_gated_qk` by **≥ +0.10** absolute accuracy at `T = 2048` and `T = 4096` (both normal prose filler and boilerplate/repetitive log filler), with stale-value overwrite error lower than `standard_rope`.
3. **Gate B3 — Non-Degenerate Deep Clock Dynamics (Anti-Collapse Check):**
   At least 8 of 12 layers maintain non-degenerate gate dynamics (`0.05 ≤ mean(g) ≤ 0.92` and within-sequence `std(g) ≥ 0.04`), refuting both Metronome Collapse (`g -> 1`) and Outlier/NoPE Collapse (`g -> 0`).
4. **Gate B4 — Hardware Throughput:**
   End-to-end training `tokens/sec` on 1× H100 (`bf16`, `T = 1024` and `T = 4096`) is **≥ 0.90×** `standard_rope`.
