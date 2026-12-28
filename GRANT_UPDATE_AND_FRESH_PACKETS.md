# Grant Update Protocol & Fresh 2026 Application Packets (3-Paper Trilogy Sync — Dec 28, 2026)

> **Important Rule:** Replace `[ARXIV_1A]`, `[ARXIV_1B]`, and `[ARXIV_2]` with your live `https://arxiv.org/abs/...` URLs **after** uploading all 3 verified arXiv tarballs below. Do **not** submit duplicate web forms to Prime Intellect or Google TRC.

## Verified Ready-to-Upload arXiv Submission Tarballs

| Paper | Verified Tarball Path | Size | Suggested arXiv Categories |
| :--- | :--- | :---: | :--- |
| **Paper 1A (`state-gated-rope`, `v0.6.0`)** | `/Users/peterwei/wokshop/state-gated-rope/paper/arxiv_submission.tar.gz` | `485 KB` | `cs.LG` (primary), `cs.CL` |
| **Paper 1B (`helical-mrope`, Stage 10 `FoX`/`CoPE` complete)** | `/Users/peterwei/wokshop/helical-mrope/paper/arxiv_submission.tar.gz` | `3.5 MB` | `cs.CV` (primary), `cs.LG`, `cs.RO` |
| **Paper 2 (`gauge-rope`, `v1.1` mechanism closure)** | `/Users/peterwei/wokshop/gauge-rope/paper/arxiv_submission.tar.gz` | `216 KB` | `cs.LG` (primary), `cs.CL`, `cs.CC` |

---

## 1. Prime Intellect Fast Compute Grants — ONE Surgical Follow-Up Email

- **When to send:** Only once **all 3 arXiv URLs are live** AND at least **4–5 business days** after your initial form submission. Do **not** re-submit the Typeform.
- **To:** `contact@primeintellect.ai` (or reply directly to your confirmation thread)
- **Subject:** `Update + 3 live arXiv preprints: Helical State-Gated RoPE (490 H100-hr Grant)`

```text
Hi Prime Intellect team,

Following up briefly on my Fast Compute Grant application ("Helical State-Gated RoPE: 350M & 1.2B Chinchilla Scaling", submitted [ORIGINAL_DATE]). Since submitting, all three companion open-source preprints under MIT license are now live on arXiv:

1. State-Gated RoPE (1D text/code/speech, 18B tokens, OLMo-2-1B RoPE lock-in proof): [ARXIV_1A] | https://github.com/metanoetes/state-gated-rope
2. Helical M-RoPE (82M-197M action-conditioned DROID/berkeley_rpt video, 94.1% zero-mask PhysKV eviction, 3-seed FoX/CoPE closure): [ARXIV_1B] | https://github.com/metanoetes/helical-mrope
3. Gauge-RoPE v1.1 (Non-Abelian SO(3)+1 Graded-Fiber attention inside unmodified FlashAttention, 3-seed Conformal-Abelian + I2b recovery + 1.25B GQA 124 FP8 + 4 BF16 64k bench): [ARXIV_2] | https://github.com/metanoetes/gauge-rope

The budget request stays unchanged at 490 H100 GPU-hours (~$1,500) — we can now include Gauge-RoPE (SO(3)+1) as a companion arm inside the exact same 350M/1.2B scaling factorial, releasing all checkpoints, Triton/JAX kernels, and eval logs under MIT.

Best,
Peter Wei
peterwei.org
```

---

## 2. Google TPU Research Cloud (TRC) — Milestone Addendum (and Optional Day-14 Distinct EOI)

- **Do NOT re-submit the `state-gated-rope` Google Form.**
- **Option A (Day 3 Milestone Addendum — once all 3 arXiv URLs are live):** Email `trc-support@google.com` **once** (factual update only, no status-check language).
- **Subject:** `Application Addendum (3 arXiv Preprints Live + Pure-JAX SO(3)+1 SplashAttention Port): Helical State-Gated RoPE — Peter Wei`

```text
Hello TRC team,

Sharing a brief factual milestone update for my pending TRC application ("Helical State-Gated RoPE: 350M & 1.2B Chinchilla Scaling", submitted [ORIGINAL_DATE] under [YOUR_GCP_EMAIL]):

1. All three MIT-licensed companion preprints are now live on arXiv:
   - State-Gated RoPE (18B tokens + OLMo-2-1B retrofit lock-in proof showing from-scratch pretraining is required): [ARXIV_1A]
   - Helical M-RoPE (197M video world models, 94.1% zero-mask physical KV eviction, 3-seed FoX/CoPE closure): [ARXIV_1B]
   - Gauge-RoPE v1.1 (Non-Abelian SO(3)+1 graded-fiber parallel transport inside unmodified attention): [ARXIV_2]
2. In addition to our existing JAX/Pallas SplashAttention module (state_gated_rope/jax_gqa_v21.py) and TPU FSDP runner (train_jax_tpu_scale.py), we have added and CPU-verified state_gated_rope/jax_graded_gqa_128.py — a pure-JAX conformal double-Cayley SU(2) associative scan (jax.lax.associative_scan + O(T) Lie-algebra custom_vjp) feeding unmodified TPU Pallas SplashAttention with <1e-5 forward, T=1 jit-decode, and jax.grad parity against PyTorch.

All 350M and 1.2B scaling checkpoints, eval logs, and JAX/Pallas kernels will be released openly under MIT. Thank you for considering the application.

Best regards,
Peter Wei
```

- **Option B (ONLY if TRC is still silent at Day 14 from original submit):** Submit one genuinely distinct TRC EOI titled **"Gauge-RoPE: Non-Abelian SO(3)+1 Parallel Transport in Pure JAX/Pallas SplashAttention (350M & 1.2B Chinchilla TPU Scaling)"** linking `https://github.com/metanoetes/state-gated-rope/blob/main/state_gated_rope/jax_graded_gqa_128.py`, `https://github.com/metanoetes/gauge-rope`, and all 3 live arXiv URLs.

---

## 3. Fresh Portal #1 — Nebius AI Builder Program (Indie-Researcher Track)

- **Target Track:** Nebius AI Builder Program (open-source / independent AI builders — not university-only academic track).
- **Ask:** `~580` H100 GPU-hours (`1x8 H100` SXM node for 3 days) to complete the 5-arm `350M` (`8B` tok/arm) + 3-arm `1.2B` (`28B` tok/arm) Abelian (`SO(2)`) vs. Non-Abelian (`SO(3)+1`) Chinchilla scaling study inside unmodified Hopper FlashAttention-3.

### Project Summary (Copy-Paste)

```text
Title: Abelian (SO(2)) vs. Non-Abelian (SO(3)+1) Event-Driven Phase Transport Inside Unmodified Hopper FlashAttention-3 (350M & 1.2B Chinchilla Scaling)

Summary:
Standard Rotary Position Embeddings (RoPE) advance phase by fixed token index, commute (trapping fixed-depth Transformers inside TC^0), and leave Values unrotated. Across three completed MIT-licensed preprints totaling >20B tokens and >6.2M real robot video frames, we show that data-driven phase transport and 14-bit Dekker double-bf16 helical damping run inside 100% unmodified Hopper cuDNN FlashAttention-3 with write-once immutable KV caches:

1. State-Gated RoPE ([ARXIV_1A]): 124M FineWeb-Edu 3-seed wins over RoPE, FoX, and RoPE-NoPE (3.45 vs 3.49 nats), flat 16k zero-shot single-doc perplexity vs Static YaRN, 56%-78% streaming 16k recall (vs 7% FoX, 10% RoPE), 125M Mimi speech noise freezing (98%), and OLMo-2-1B surgery proving from-scratch pretraining is required.
2. Helical M-RoPE ([ARXIV_1B]): 82M-197M action-conditioned DROID and moving wrist-cam video world models achieving 89%-94% zero-mask physical KV eviction, 0/32 post-pause freezes (vs 11-26/32 on M-RoPE/Sink+W/FoX), 2.15x-2.70x H100 decode speedup, and 3-seed Stage-10 closure against FoX, EMA-FoX, and CoPE.
3. Gauge-RoPE v1.1 ([ARXIV_2]): Role-split Graded-Fiber Non-Abelian SO(3)+1 transport via zero-trig conformal double-Cayley (quat_cayley2) and micro-tiled (TILE_NB=8) Triton kernels. Beats RoPE, Exact-Twin, and Conformal-Abelian SO(2)^30 3/3 seeds on 124M FineWeb+Python, achieves 2/3 OOD A_5 state-tracking grokking (85.2%/77.0% at L=96 vs 0/3 controls) with 2.6x-4.0x lower catastrophic forgetting, and hits 85.9% (4k) / 92.5% (16k) of compiled 1.25B GQA RoPE training speed with 0.999664 cosine at 64k under hybrid 124 FP8 E4M3FN + 4 BF16 KV quantization.

Compute Request (~580 H100 GPU-hours / 1x8 H100 for 3 days):
Run our pre-registered, PyTorch DDP + Triton-verified Chinchilla scaling study on 85% FineWeb-Edu + 15% StarCoder Python (T_train=4096 -> T_eval=64k zero-shot RULER, RepoBench-P, continual SFT): Stage 1 (334.7M 8:4 GQA x 8B tokens across RoPE, FoX, Helical SO(2), and Gauge SO(3)+1) and Stage 2 (1.17B 16:4 GQA x 28B tokens comparing RoPE vs winning Abelian and Non-Abelian arms). All weights, Triton/JAX kernels, raw JSON logs, and reproduction scripts will be released under MIT.
```

---

## 4. Fresh Portal #2 — Modal Research / DevRel Case-Study Credits (`Modal for Builders`)

- **To:** `research@modal.com` (and/or Modal for Builders open-source application — **skip VC-only Startup Program**)
- **Subject:** `Open-source FA3 research trilogy built 100% on Modal H100s — staged credits / engineering post`

```text
Hi Modal team,

I am an independent researcher who has run all of my recent FlashAttention-3 / Triton research serverlessly on Modal H100s (profile: metanoetes) across three completed MIT-licensed preprints now live on arXiv:

1. State-Gated RoPE (23 matched 124M FineWeb runs, 127M GQA, 9 Mimi speech runs, OLMo-2-1B surgery): [ARXIV_1A] | https://github.com/metanoetes/state-gated-rope
2. Helical M-RoPE (82M-197M DROID & berkeley_rpt video world models, 94.1% zero-mask PhysKV eviction, 3-seed FoX/CoPE closure): [ARXIV_1B] | https://github.com/metanoetes/helical-mrope
3. Gauge-RoPE v1.1 (Non-Abelian SO(3)+1 micro-tiled Triton kernels inside unmodified Hopper FA3, 1.25B GQA 124 FP8 + 4 BF16 64k scaling): [ARXIV_2] | https://github.com/metanoetes/gauge-rope

Every repo ships reproducible modal_*.py H100 harnesses with volume caching and pre-registered kill gates. I am applying for staged Modal for Builders / Research credits ($2,000-$4,000: Stage 1 350M Chinchilla milestone -> unlock Stage 2 1.2B GQA scaling on 4x/8x H100), and would also love to co-author a technical engineering post showcasing how an independent researcher ran >20B tokens and custom Hopper Triton/FA3 kernels serverlessly on Modal.

Best,
Peter Wei
peterwei.org
```

---

## 5. Fresh Portal #3 — Lambda Research Grant (`$3,500–$5,000` H100 Credits)

- **Use:** Same copy-paste technical summary from Section 3 (adjust ask to **`$4,000–$5,000` in H100 cloud credits**, noting full MIT open-source weights + mechanistic `I2b` interpretability suite + verified `train_gqa_scale.py` DDP runner).
