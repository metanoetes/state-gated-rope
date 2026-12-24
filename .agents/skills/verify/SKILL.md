---
name: verify
description: >-
  Adversarial end-to-end verification and pre-flight audit for state-gated-rope.
  Use before committing/shipping changes, submitting grant or arXiv updates, or
  launching paid Modal H100 / Google TRC TPU scaling runs (skip for typo-only prose edits).
---

# Verify `state-gated-rope`

Run this skill from the `state-gated-rope` repository root whenever kernel, attention, training runner, JAX/TPU port, or manuscript files change. Do not rely on unit tests alone: actively check frozen baselines and try to break new paths before spending GPU/TPU hours.

## Steps

1. **Run the 6-gate adversarial verification script**:
   Execute [verify_repo.py](./scripts/verify_repo.py) using the project virtual environment:
   ```bash
   .venv/bin/python .agents/skills/verify/scripts/verify_repo.py
   ```
   This script enforces:
   - **Gate 1 (Frozen Confirmatory Integrity & GQA Math Isomorphism)**: `PREREG*.md`, `SCALING_PLAN_350M_1P3B.md`, and `results/*` are untouched vs. `origin/main`, all 9 published `124M` arms in `bpe_124m.py` hold bit-exact (`0.0` drift) parity vs. `origin/main`, and all 4 pre-registered GQA scaling arms (`standard_gqa_rope`, `fox_dekker_gqa`, `split_ema2_linear_gqa`, `helical_gqa_v21`) + `jax_gqa_v21` hold forward, KV-cache decode, and backward-gradient mathematical isomorphism (`< 1e-5` `fp32` max error) against `origin/main` so Zone-1 kernel/throughput optimizations cannot silently alter model math.
   - **Gate 2 (Parameter Parity & 32-Byte TensorCore/MXU Alignment)**: `124M`, `350M` (`2:1` GQA), and `1.2B` (`4:1` GQA) arms hold `d_ff_l % 16 == 0` across all blocks, `0` dead `W_qkvu` rows, and exact parameter-table sync with `SCALING_PLAN_350M_1P3B.md`.
   - **Gate 3 (Adversarial Break-It Probes)**: `.bfloat16()` `fp32` `inv_freq` preservation, `64k` 14-bit Dekker `< 0.02`-nat precision bound, `fp16` rejection guards, `NaN`-poisoned unwritten KV-cache immunity, out-of-bounds zero-mutation guarantees, BOS-free `a^12` role-split bifurcation (`eps_0 == 0` vs. `0.85` ruler), and non-smoke zero-token-repetition shard guards.
   - **Gate 4 (Cross-Framework PyTorch ↔ JAX/TPU Parity & Zero-Recompile Decode)**: PyTorch vs. JAX forward/backward/`bf16` Dekker gradients, TPU Pallas `splash_attention` (`interpret=True` GQA & MQA), and `1`-compile static-shape `jax.jit` autoregressive decoding (`_cache_size() == 1`).
   - **Gate 5 (Manuscript & arXiv Tarball Hygiene)**: `paper/arxiv_submission.tar.gz` has zero macOS `._*` AppleDouble or stray entries and matches `paper/main.tex` + `paper/main.bbl` byte-for-byte.

2. **Run the full `pytest` suite**:
   ```bash
   .venv/bin/pytest -q
   ```

3. **Probe any newly touched surface directly**:
   If you added or modified a runner, CLI flag, or kernel path not covered above, exercise it with adversarial inputs (odd/non-power-of-two `T`, `B > 1` heterogeneous `pos_tensor`, checkpoint mid-run interrupt & `--resume`, `--no-compile`, flag off) and try to break it.

4. **Report concrete evidence**:
   State exact commands run, each gate's measured drift/spread/compile count, `pytest` pass count + wall time, and any failure verbatim.
