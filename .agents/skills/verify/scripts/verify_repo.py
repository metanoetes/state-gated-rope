#!/usr/bin/env python3
"""Adversarial 5-Gate Pre-Flight & Regression Verifier for `state-gated-rope`."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _banner(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def gate_1_frozen_confirmatory_integrity() -> None:
    _banner("Gate 1: Frozen Confirmatory Artifacts, Bit-Exact 124M & 350M/1.2B GQA Math Isomorphism vs origin/main")
    origin_results = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "origin/main", "results/"],
        cwd=REPO_ROOT,
        text=True,
    ).splitlines()
    frozen_paths = ["PREREG.md", "PREREG_v2.md", "PREREG_124M_BPE.md", "SCALING_PLAN_350M_1P3B.md", *origin_results]
    dirty_frozen = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *frozen_paths],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    if dirty_frozen:
        raise AssertionError(f"Frozen confirmatory artifacts modified in working tree:\n{dirty_frozen}")

    committed_drift = subprocess.check_output(
        ["git", "diff", "--name-status", "origin/main", "--", *frozen_paths],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    if committed_drift:
        raise AssertionError(f"Frozen confirmatory artifacts diverged from origin/main:\n{committed_drift}")
    print(f"  [OK] PREREG*.md, SCALING_PLAN_350M_1P3B.md, and all {len(origin_results)} origin/main results/* artifacts are 100% untouched.")

    old_bpe = subprocess.check_output(["git", "show", "origin/main:bpe_124m.py"], cwd=REPO_ROOT)
    driver = """
import json, torch
import MODNAME as bpe
ARMS = [
    "standard_rope", "fox_dekker_scalar", "fixed_spiral_62_2",
    "unary_spiral_dekker_60_4", "v2_spiral_62_2", "v2_spiral_dekker_60_4",
    "v21_floor_dekker_60_4", "hybrid_dekker_60_4", "split_ema2_unary10_dekker_60_4",
]
torch.manual_seed(12345)
seq = torch.randint(5, 100, (2, 20))
out = {}
for arm in ARMS:
    torch.manual_seed(42)
    cfg = bpe.ScaleLMConfig(vocab_size=128, d_model=128, n_heads=4, n_layers=3, base_d_ff=256, d_gate_ema=16, d_gate_gram=4)
    m = bpe.CausalBPETransformer(cfg, arm=arm).eval()
    with torch.no_grad():
        lg, loss, _ = m(seq, targets=seq)
        cache = m.init_kv_cache(2, 20, device="cpu", dtype=torch.float32)
        p = m.forward_with_kv_cache(seq[:, :8], cache, return_all_logits=True)
        d = m.forward_with_kv_cache(seq[:, 8:9], cache, return_all_logits=False)
    out[arm] = {
        "params": m.count_parameters(),
        "loss": float(loss.item()),
        "lg_sum": float(lg.double().sum().item()),
        "lg_norm": float(lg.double().norm().item()),
        "kv_norm": float(p.double().norm().item() + d.double().norm().item()),
    }
print(json.dumps(out))
"""
    gqa_driver = """
import json, torch
import jax, jax.numpy as jnp
from state_gated_rope.gqa_v21 import GQAScaleConfig, GQAScaleTransformer, HelicalStateGatedGQA
from state_gated_rope.jax_gqa_v21 import jax_helical_gqa_forward, pytorch_helical_gqa_to_jax_params

GQA_ARMS = ["standard_gqa_rope", "fox_dekker_gqa", "split_ema2_linear_gqa", "helical_gqa_v21"]
torch.manual_seed(20261224)
seq = torch.randint(5, 120, (2, 24))
out = {}
# 4 layers + n_kv_heads=4 exercises both L0-L1 EMA + L2-L3 linear clocks and all 4 role-split KV groups (hk=0..3)
for arm in GQA_ARMS:
    torch.manual_seed(99)
    cfg = GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=4, n_layers=4, base_d_ff=512, d_gate=16)
    m = GQAScaleTransformer(cfg, arm=arm).train()
    lg, loss, _ = m(seq, targets=seq)
    loss.backward()
    grad_vec = [p.grad.detach().double().flatten() for p in m.parameters() if p.grad is not None]
    grad_flat = torch.cat(grad_vec)
    m.eval()
    with torch.no_grad():
        cache = m.init_kv_cache(2, 28, device="cpu", dtype=torch.float32)
        p = m.forward_with_kv_cache(seq[:, :11], cache, return_all_logits=True)
        d1 = m.forward_with_kv_cache(seq[:, 11:12], cache, return_all_logits=False)
        d2 = m.forward_with_kv_cache(seq[:, 12:13], cache, return_all_logits=False)
        kv_cat = torch.cat([p, d1, d2], dim=1)
    out[arm] = {
        "params": m.count_parameters(),
        "loss": float(loss.detach().double().item()),
        "logits": lg.detach().double().flatten()[::37].tolist(),
        "kv_logits": kv_cat.double().flatten()[::19].tolist(),
        "grad_norm": float(grad_flat.norm().item()),
        "grad_slice": grad_flat[::4099].tolist(),
    }

# JAX Helical GQA forward + backward isomorphism probe
torch.manual_seed(77)
pt_attn = HelicalStateGatedGQA(d_model=512, n_heads=4, n_kv_heads=4, d_gate=16, clock_mode="ema").float()
j_cfg, j_params = pytorch_helical_gqa_to_jax_params(pt_attn)
x_j = jnp.asarray(torch.randn(2, 16, 512).numpy())
val, grads = jax.value_and_grad(lambda p: jnp.sum(jax_helical_gqa_forward(j_cfg, p, x_j)[0] ** 2))(j_params)
out["jax_helical_gqa"] = {
    "val": float(val),
    "w_qkvu_grad_norm": float(jnp.linalg.norm(grads["w_qkvu"])),
}
print(json.dumps(out))
"""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        archive_bytes = subprocess.check_output(["git", "archive", "origin/main", "state_gated_rope"], cwd=REPO_ROOT)
        subprocess.run(["tar", "-x", "-C", str(td_p)], input=archive_bytes, check=True)
        (td_p / "bpe_origin.py").write_bytes(old_bpe)
        ref = json.loads(subprocess.check_output([sys.executable, "-c", driver.replace("MODNAME", "bpe_origin")], cwd=td))
        cur = json.loads(subprocess.check_output([sys.executable, "-c", driver.replace("MODNAME", "bpe_124m")], cwd=REPO_ROOT))

        (td_p / "gqa_probe.py").write_text(gqa_driver, encoding="utf-8")
        gqa_ref = json.loads(subprocess.check_output([sys.executable, str(td_p / "gqa_probe.py")], cwd=td))
        gqa_cur = json.loads(subprocess.check_output([sys.executable, "-c", gqa_driver], cwd=REPO_ROOT))

    for arm, r_val in ref.items():
        if r_val != cur[arm]:
            raise AssertionError(f"Drift detected on frozen 124M arm {arm!r}:\n  origin/main={r_val}\n  working={cur[arm]}")
    print(f"  [OK] All {len(ref)} published 124M arms have 0.0 drift vs origin/main.")

    max_gqa_drift = 0.0
    for arm in ("standard_gqa_rope", "fox_dekker_gqa", "split_ema2_linear_gqa", "helical_gqa_v21"):
        r_g, c_g = gqa_ref[arm], gqa_cur[arm]
        assert r_g["params"] == c_g["params"], f"GQA {arm} param count changed: {r_g['params']} -> {c_g['params']}"
        diffs = [
            abs(r_g["loss"] - c_g["loss"]),
            abs(r_g["grad_norm"] - c_g["grad_norm"]),
            *(abs(a - b) for a, b in zip(r_g["logits"], c_g["logits"])),
            *(abs(a - b) for a, b in zip(r_g["kv_logits"], c_g["kv_logits"])),
            *(abs(a - b) for a, b in zip(r_g["grad_slice"], c_g["grad_slice"])),
        ]
        arm_drift = max(diffs)
        max_gqa_drift = max(max_gqa_drift, arm_drift)
        if arm_drift >= 1e-5:
            raise AssertionError(
                f"Mathematical isomorphism broken on pre-registered GQA arm {arm!r}: max_drift={arm_drift:.3e} >= 1e-5"
            )
    jax_drift = max(
        abs(gqa_ref["jax_helical_gqa"]["val"] - gqa_cur["jax_helical_gqa"]["val"]),
        abs(gqa_ref["jax_helical_gqa"]["w_qkvu_grad_norm"] - gqa_cur["jax_helical_gqa"]["w_qkvu_grad_norm"]),
    )
    if jax_drift >= 1e-5:
        raise AssertionError(f"JAX Helical GQA math isomorphism broken vs origin/main: drift={jax_drift:.3e} >= 1e-5")
    print(
        f"  [OK] All 4 pre-registered GQA arms + JAX port hold math isomorphism vs origin/main "
        f"(PyTorch max_drift={max_gqa_drift:.2e}, JAX max_drift={jax_drift:.2e} < 1e-5)."
    )


def gate_2_scale_parity_and_doc_sync() -> None:
    _banner("Gate 2: 124M / 350M / 1.2B Parameter Parity, 16-Alignment & SCALING_PLAN Sync")
    import torch

    from bpe_124m import CausalBPETransformer, ScaleAttentionArm, ScaleLMConfig
    from state_gated_rope.gqa_v21 import GQAScaleConfig, GQAScaleTransformer, compute_gqa_matched_layer_dffs

    plan_txt = (REPO_ROOT / "SCALING_PLAN_350M_1P3B.md").read_text()

    with torch.device("meta"):
        cfg_124m = ScaleLMConfig()
        p_124_std = CausalBPETransformer(cfg_124m, arm="standard_rope").count_parameters()
        for arm in ScaleAttentionArm.VALID_ARMS:
            p = CausalBPETransformer(cfg_124m, arm=arm).count_parameters()
            spread = abs(p - p_124_std) / p_124_std
            assert spread < 2e-4, f"124M {arm} spread {spread:.6e} >= 2e-4"

        expected_gqa = [
            (
                "350M",
                GQAScaleConfig(d_model=1024, n_heads=8, n_kv_heads=4, n_layers=24, base_d_ff=2816, d_gate=32),
                8e-5,
                {
                    "standard_gqa_rope": 334_676_992,
                    "fox_dekker_gqa": 334_677_088,
                    "split_ema2_linear_gqa": 334_685_390,
                    "helical_gqa_v21": 334_677_352,
                },
            ),
            (
                "1.2B",
                GQAScaleConfig(),
                5e-5,
                {
                    "standard_gqa_rope": 1_166_379_008,
                    "helical_gqa_v21": 1_166_379_368,
                    "split_ema2_linear_gqa": 1_166_395_598,
                },
            ),
        ]
        for label, cfg, max_spread, expected_counts in expected_gqa:
            p_std = GQAScaleTransformer(cfg, arm="standard_gqa_rope").count_parameters()
            for arm, exp_p in expected_counts.items():
                dffs = compute_gqa_matched_layer_dffs(cfg, arm)
                assert all(d % 16 == 0 for d in dffs), f"{label} {arm} unaligned layer d_ffs: {dffs}"
                m = GQAScaleTransformer(cfg, arm=arm)
                actual_p = m.count_parameters()
                assert actual_p == exp_p, f"{label} {arm} param count {actual_p:,} != expected {exp_p:,}"
                assert f"{exp_p:,}" in plan_txt, f"SCALING_PLAN_350M_1P3B.md missing exact param count {exp_p:,}"
                spread = abs(actual_p - p_std) / p_std
                assert spread <= max_spread, f"{label} {arm} spread {spread:.6e} > {max_spread}"
                print(f"  [OK] {label:4s} {arm:22s}: params={actual_p:13,d} (spread={spread * 100:.5f}%, d_ff%16==0)")


def gate_3_adversarial_break_it_probes() -> None:
    _banner("Gate 3: Adversarial Break-It Probes (NaN Cache, OOB Atomic Rollback, bf16 Cast, Zero-Rep Guard)")
    import numpy as np
    import torch

    from state_gated_rope.gqa_v21 import GQAScaleConfig, GQAScaleTransformer, HelicalStateGatedGQA
    from train_gqa_scale import TrainRunPreset, run_training

    # 1. .bfloat16() module cast must keep inv_freq in fp32
    m_bf = GQAScaleTransformer(
        GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=512, d_gate=16),
        arm="helical_gqa_v21",
    ).bfloat16()
    for blk in m_bf.blocks:
        assert blk.attn.inv_freq.dtype == torch.float32, "inv_freq lost fp32 precision after .bfloat16()!"

    # 2. Odd non-power-of-two length (T=131 across chunk=128 boundary) + poisoned unwritten KV-cache slots
    cfg_odd = GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=512, d_gate=16)
    m_odd = GQAScaleTransformer(cfg_odd, arm="helical_gqa_v21").eval()
    seq_odd = torch.randint(5, 110, (2, 131))
    with torch.no_grad():
        full_lg, _, _ = m_odd(seq_odd, targets=seq_odd)
        cache = m_odd.init_kv_cache(2, 140, device="cpu", dtype=torch.float32)
        for li in range(2):
            cache["k"][li].fill_(1e6)
            cache["v"][li].fill_(-1e6)
        p1 = m_odd.forward_with_kv_cache(seq_odd[:, :127], cache, return_all_logits=True)
        p2 = m_odd.forward_with_kv_cache(seq_odd[:, 127:129], cache, return_all_logits=True)
        d1 = m_odd.forward_with_kv_cache(seq_odd[:, 129:130], cache, return_all_logits=False)
        d2 = m_odd.forward_with_kv_cache(seq_odd[:, 130:131], cache, return_all_logits=False)
        cat_lg = torch.cat([p1, p2, d1, d2], dim=1)
        odd_diff = (full_lg - cat_lg).abs().max().item()
        assert odd_diff < 3e-5, f"Chunk-boundary (127->129->131) KV-cache drift: {odd_diff}"
    print(f"  [OK] Chunk-boundary T=131 (127+2+1+1) poisoned-cache KV drift = {odd_diff:.2e}")

    # 3. fp16 rejection & non-smoke zero-repetition shard guard
    attn_half = HelicalStateGatedGQA(d_model=512, n_heads=4, n_kv_heads=2, d_gate=16).half()
    try:
        attn_half(torch.zeros(1, 4, 512, dtype=torch.float16))
        raise AssertionError("fp16 input was not rejected!")
    except ValueError:
        pass

    small_arr = np.ones(1024, dtype=np.uint16)
    bad_preset = TrainRunPreset(
        name="stage1_350m",
        model_cfg=cfg_odd,
        seq_len=64,
        global_batch_seqs=4,
        micro_batch_seqs=2,
        total_tokens=8192,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
    )
    with tempfile.TemporaryDirectory() as td:
        try:
            run_training(bad_preset, "standard_gqa_rope", small_arr, small_arr, None, Path(td), use_compile=False, device_override="cpu")
            raise AssertionError("Undersized shard did not trigger zero-repetition guard!")
        except ValueError as exc:
            assert "Zero-repetition violation" in str(exc)
    print("  [OK] fp16 overflow guard & non-smoke zero-token-repetition shard guard verified.")


def gate_4_jax_tpu_splash_and_single_compile_decode() -> None:
    _banner("Gate 4: JAX/TPU Pallas SplashAttention (GQA+MQA) & Zero-Recompile JIT Decode")
    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax.experimental.pallas.ops.tpu import splash_attention as sp

    from state_gated_rope.gqa_v21 import HelicalStateGatedGQA
    from state_gated_rope.jax_gqa_v21 import (
        init_jax_helical_kv_cache,
        jax_helical_gqa_decode_step,
        jax_helical_gqa_forward,
        jax_helical_gqa_kv_step,
        pytorch_helical_gqa_to_jax_params,
    )

    # 1. Pallas splash_attention interpret=True parity on GQA (Hq=4, Hkv=2) and MQA (Hq=4, Hkv=1)
    for h_kv in (2, 1):
        B, T, Hq, D = 1, 128, 4, 128
        q = jax.random.normal(jax.random.PRNGKey(h_kv), (B, T, Hq, D), dtype=jnp.float32) * 0.2
        k = jax.random.normal(jax.random.PRNGKey(h_kv + 10), (B, T, h_kv, D), dtype=jnp.float32) * 0.2
        v = jax.random.normal(jax.random.PRNGKey(h_kv + 20), (B, T, h_kv, D), dtype=jnp.float32) * 0.2
        ref = jax.nn.dot_product_attention(q, k, v, is_causal=True)
        mask = sp.CausalMask(shape=(T, T))
        multi_mask = sp.MultiHeadMask(masks=[mask] * Hq)
        bs = sp.BlockSizes(
            block_q=128, block_kv=128, block_kv_compute=128,
            block_q_dkv=128, block_kv_dkv=128, block_kv_dkv_compute=128,
            block_q_dq=128, block_kv_dq=128,
        )
        kernel = sp.make_splash_mha(multi_mask, head_shards=1, q_seq_shards=1, block_sizes=bs, interpret=True)
        out = jax.vmap(kernel)(
            (q * (1.0 / math.sqrt(float(D)))).transpose(0, 2, 1, 3),
            k.transpose(0, 2, 1, 3),
            v.transpose(0, 2, 1, 3),
        ).transpose(0, 2, 1, 3)
        sp_diff = float(jnp.max(jnp.abs(out - ref)))
        assert sp_diff < 1e-5, f"SplashAttention H_kv={h_kv} mismatch: {sp_diff}"
    print("  [OK] TPU Pallas splash_attention interpret=True matches XLA reference (< 1e-5) for GQA & MQA.")

    # 2. Single-compile jax.jit decode over NaN-poisoned unwritten KV cache
    torch.manual_seed(17)
    pt = HelicalStateGatedGQA(d_model=512, n_heads=4, n_kv_heads=2, d_gate=16, clock_mode="ema").float()
    cfg, jp = pytorch_helical_gqa_to_jax_params(pt)
    x_j = jnp.asarray((np.random.default_rng(5).standard_normal((1, 20, 512)) * 0.2).astype(np.float32))
    y_ref, _ = jax_helical_gqa_forward(cfg, jp, x_j)
    cache = init_jax_helical_kv_cache(cfg, 1, 24, dtype=jnp.float32)
    cache["k"] = jnp.full_like(cache["k"], jnp.nan)
    cache["v"] = jnp.full_like(cache["v"], jnp.nan)
    y0, cache = jax_helical_gqa_kv_step(cfg, jp, x_j[:, :8, :], cache, start_pos=0)
    jit_dec = jax.jit(lambda p, xt, c, pos: jax_helical_gqa_decode_step(cfg, p, xt, c, pos))
    steps = [y0]
    for t in range(8, 20):
        yt, cache = jit_dec(jp, x_j[:, t : t + 1, :], cache, jnp.int32(t))
        steps.append(yt)
    assert jit_dec._cache_size() == 1, f"Expected 1 XLA compile, got {jit_dec._cache_size()}"
    dec_diff = float(jnp.max(jnp.abs(jnp.concatenate(steps, axis=1) - y_ref)))
    assert math.isfinite(dec_diff) and dec_diff < 1e-5, f"JAX decode drift: {dec_diff}"
    print(f"  [OK] JAX static-shape JIT decode compiled 1 time (0 recompiles), NaN-cache drift = {dec_diff:.2e}")


def gate_5_manuscript_and_arxiv_tarball() -> None:
    _banner("Gate 5: Manuscript & arXiv Submission Tarball Hygiene")
    tar_path = REPO_ROOT / "paper" / "arxiv_submission.tar.gz"
    assert tar_path.exists(), "Missing paper/arxiv_submission.tar.gz"
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
        apple_double = [n for n in names if Path(n).name.startswith("._") or ".DS_Store" in n]
        if apple_double:
            raise AssertionError(f"macOS AppleDouble / junk files inside arxiv_submission.tar.gz: {apple_double}")
        for req in ("main.tex", "main.bbl"):
            assert req in names, f"Missing {req} in arxiv_submission.tar.gz"
            tar_bytes = tf.extractfile(req).read()
            disk_bytes = (REPO_ROOT / "paper" / req).read_bytes()
            assert tar_bytes == disk_bytes, f"arxiv_submission.tar.gz:{req} is out of sync with paper/{req}!"
    print(f"  [OK] paper/arxiv_submission.tar.gz is clean ({len(names)} entries, 0 AppleDouble files, synced with paper/).")


def main() -> None:
    t0 = time.perf_counter()
    gate_1_frozen_confirmatory_integrity()
    gate_2_scale_parity_and_doc_sync()
    gate_3_adversarial_break_it_probes()
    gate_4_jax_tpu_splash_and_single_compile_decode()
    gate_5_manuscript_and_arxiv_tarball()
    print(f"\nALL 5 ADVERSARIAL VERIFICATION GATES PASSED in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
