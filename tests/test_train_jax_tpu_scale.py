"""Tests for `train_jax_tpu_scale.py`: 4-arm full-transformer PyTorch <-> JAX parity, remat, resume, & RULER bridge."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from state_gated_rope.gqa_v21 import GQAScaleConfig, GQAScaleTransformer
from state_gated_rope.jax_gqa_v21 import tpu_splash_gqa_attention
from train_gqa_scale import TrainRunPreset, evaluate_gqa_ruler_and_clocks, get_preset
from train_jax_tpu_scale import (
    copy_jax_params_into_pytorch_transformer,
    count_jax_parameters,
    evaluate_jax_gqa_ruler_and_clocks,
    jax_transformer_forward,
    pytorch_transformer_to_jax_params,
    resolve_train_shard_path,
    run_jax_training,
)


@pytest.mark.parametrize(
    "arm",
    ["standard_gqa_rope", "fox_dekker_gqa", "split_ema2_linear_gqa", "helical_gqa_v21"],
)
def test_full_transformer_4_arm_pytorch_jax_forward_loss_grad_and_roundtrip_parity(arm: str) -> None:
    """Every pre-registered GQA arm must match PyTorch forward logits, CE loss, and backward gradients (< 1e-4)."""
    torch.manual_seed(2026)
    # 4 layers + n_kv_heads=4 exercises both L0-L1 EMA + L2-L3 linear clocks and all 4 role-split KV groups
    cfg = GQAScaleConfig(
        vocab_size=128,
        d_model=512,
        n_heads=4,
        n_kv_heads=4,
        n_layers=4,
        base_d_ff=512,
        d_gate=16,
        rope_base=500_000.0,
        param_match=True,
    )
    pt_model = GQAScaleTransformer(cfg, arm=arm).float().train()
    spec, jax_params = pytorch_transformer_to_jax_params(pt_model)

    assert count_jax_parameters(jax_params) == pt_model.count_parameters()

    rng = np.random.default_rng(42)
    x_np = rng.integers(3, 120, size=(2, 24), dtype=np.int64)
    y_np = rng.integers(3, 120, size=(2, 24), dtype=np.int64)

    logits_pt, loss_pt, _ = pt_model(torch.from_numpy(x_np), targets=torch.from_numpy(y_np))
    assert loss_pt is not None
    loss_pt.backward()

    logits_jax, loss_jax = jax_transformer_forward(
        spec,
        jax_params,
        jnp.asarray(x_np, dtype=jnp.int32),
        targets=jnp.asarray(y_np, dtype=jnp.int32),
        compute_dtype=jnp.float32,
        remat_blocks=False,
    )
    assert loss_jax is not None
    assert abs(float(loss_jax) - float(loss_pt.item())) < 2e-5
    assert np.max(np.abs(np.asarray(logits_jax) - logits_pt.detach().numpy())) < 1e-4

    # Verify remat_blocks=True produces identical loss and gradients
    def _loss_only(p: dict, remat: bool) -> jax.Array:
        _, l_val = jax_transformer_forward(
            spec,
            p,
            jnp.asarray(x_np, dtype=jnp.int32),
            targets=jnp.asarray(y_np, dtype=jnp.int32),
            compute_dtype=jnp.float32,
            remat_blocks=remat,
        )
        assert l_val is not None
        return l_val

    grads_noremat = jax.grad(lambda p: _loss_only(p, False))(jax_params)
    grads_remat = jax.grad(lambda p: _loss_only(p, True))(jax_params)

    for g_a, g_b in zip(jax.tree_util.tree_leaves(grads_noremat), jax.tree_util.tree_leaves(grads_remat)):
        assert np.max(np.abs(np.asarray(g_a) - np.asarray(g_b))) < 1e-6

    # Check tied embedding gradient and layer-0 / layer-3 attention & MLP gradients against PyTorch
    assert pt_model.tok_emb.weight.grad is not None
    assert np.max(np.abs(np.asarray(grads_noremat["tok_emb"]) - pt_model.tok_emb.weight.grad.numpy())) < 1e-4

    for li in (0, 3):
        pt_blk = pt_model.blocks[li]
        jg = grads_noremat["blocks"][li]
        assert np.max(np.abs(np.asarray(jg["w_gate_up"]) - pt_blk.gate_up.weight.grad.numpy().T)) < 1e-4
        assert np.max(np.abs(np.asarray(jg["w_down"]) - pt_blk.down.weight.grad.numpy().T)) < 1e-4
        if arm == "standard_gqa_rope":
            assert np.max(np.abs(np.asarray(jg["attn"]["w_qkv"]) - pt_blk.attn.qkv.weight.grad.numpy().T)) < 1e-4
        else:
            assert np.max(np.abs(np.asarray(jg["attn"]["w_qkvu"]) - pt_blk.attn.qkvu.weight.grad.numpy().T)) < 1e-4

    # Round-trip JAX -> fresh PyTorch transformer must reproduce bit-identical logits
    pt_fresh = GQAScaleTransformer(cfg, arm="standard_gqa_rope" if arm == "standard_gqa_rope" else arm).float().eval()
    copy_jax_params_into_pytorch_transformer(spec, jax_params, pt_model=pt_fresh)
    with torch.no_grad():
        lg_orig, _, _ = pt_model.eval()(torch.from_numpy(x_np), targets=torch.from_numpy(y_np))
        lg_rt, _, _ = pt_fresh(torch.from_numpy(x_np), targets=torch.from_numpy(y_np))
    assert torch.equal(lg_orig, lg_rt)


def test_jax_tpu_runner_smoke_resume_pytorch_export_and_zero_rep_guard(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    train_arr = rng.integers(5, 180, size=16384, dtype=np.uint16)
    val_arr = rng.integers(5, 180, size=16384, dtype=np.uint16)

    # Step 1..2 with remat enabled
    p1 = get_preset("mini_smoke", total_tokens_override=512)
    out1 = run_jax_training(
        preset=p1,
        arm="split_ema2_linear_gqa",
        train_tokens=train_arr,
        val_prose_tokens=val_arr,
        val_code_tokens=val_arr,
        out_dir=tmp_path,
        seed=11,
        use_bf16=False,
        remat_blocks=True,
        eval_interval=1,
        ckpt_interval=1,
        eval_ruler=False,
    )
    assert out1["total_steps"] == 2 and len(out1["history"]) == 2

    # Resume step 2 -> 3 + export PyTorch checkpoint + run zero-shot RULER & clock hierarchy audit
    p2 = get_preset("mini_smoke", total_tokens_override=768)
    out2 = run_jax_training(
        preset=p2,
        arm="split_ema2_linear_gqa",
        train_tokens=train_arr,
        val_prose_tokens=val_arr,
        val_code_tokens=val_arr,
        out_dir=tmp_path,
        seed=11,
        use_bf16=False,
        remat_blocks=True,
        eval_interval=1,
        ckpt_interval=1,
        eval_ruler=True,
    )
    assert out2["total_steps"] == 3 and len(out2["history"]) == 1
    assert out2["history"][0]["step"] == 3
    assert Path(out2["exported_pytorch_checkpoint"]).exists()
    assert "T64" in out2["zero_shot_ruler"]["horizons"]
    assert len(out2["zero_shot_ruler"]["clock_hierarchy"]) == 4

    # Non-smoke zero-token-repetition shard guard
    bad_preset = TrainRunPreset(
        name="stage1_350m",
        model_cfg=p1.model_cfg,
        seq_len=64,
        global_batch_seqs=4,
        micro_batch_seqs=2,
        total_tokens=32_768,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
    )
    with pytest.raises(ValueError, match="Zero-repetition violation"):
        run_jax_training(
            preset=bad_preset,
            arm="helical_gqa_v21",
            train_tokens=train_arr,
            val_prose_tokens=val_arr,
            val_code_tokens=None,
            out_dir=tmp_path / "guard",
            use_bf16=False,
        )


def test_jax_train_mixed_resolution_splash_helper_and_native_ruler_parity(tmp_path: Path) -> None:
    # 1. `resolve_train_shard_path` prefers `train_mixed.bin` over `train.bin`
    with pytest.raises(FileNotFoundError):
        resolve_train_shard_path(tmp_path)
    (tmp_path / "train.bin").write_bytes(b"\x00\x00")
    assert resolve_train_shard_path(tmp_path) == tmp_path / "train.bin"
    (tmp_path / "train_mixed.bin").write_bytes(b"\x00\x00")
    assert resolve_train_shard_path(tmp_path) == tmp_path / "train_mixed.bin"

    # 2. Shared `tpu_splash_gqa_attention(..., interpret=True)` matches XLA `dot_product_attention`
    q = jax.random.normal(jax.random.PRNGKey(0), (2, 128, 4, 128), dtype=jnp.float32) * 0.2
    k = jax.random.normal(jax.random.PRNGKey(1), (2, 128, 2, 128), dtype=jnp.float32) * 0.2
    v = jax.random.normal(jax.random.PRNGKey(2), (2, 128, 2, 128), dtype=jnp.float32) * 0.2
    ref = jax.nn.dot_product_attention(q, k, v, is_causal=True)
    out = tpu_splash_gqa_attention(q, k, v, mesh=None, interpret=True)
    assert float(jnp.max(jnp.abs(out - ref))) < 1e-5

    # 3. Native `@jax.jit` `evaluate_jax_gqa_ruler_and_clocks` matches PyTorch `evaluate_gqa_ruler_and_clocks`
    torch.manual_seed(404)
    cfg = GQAScaleConfig(vocab_size=256, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=512, d_gate=16)
    pt_m = GQAScaleTransformer(cfg, arm="helical_gqa_v21").float().eval()
    spec, jax_p = pytorch_transformer_to_jax_params(pt_m)
    val_toks = np.random.default_rng(7).integers(5, 180, size=512, dtype=np.uint16)

    pt_res = evaluate_gqa_ruler_and_clocks(pt_m, val_toks, seq_lengths=(64,), n_eval=4, batch_size=2, device="cpu")
    jax_res = evaluate_jax_gqa_ruler_and_clocks(
        spec, jax_p, val_toks, seq_lengths=(64,), n_eval=4, batch_size=2, compute_dtype=jnp.float32
    )
    assert pt_res["horizons"]["T64"]["niah_acc"] == jax_res["horizons"]["T64"]["niah_acc"]
    assert pt_res["horizons"]["T64"]["overwritten_acc"] == jax_res["horizons"]["T64"]["overwritten_acc"]
    assert pt_res["horizons"]["T64"]["untouched_acc"] == jax_res["horizons"]["T64"]["untouched_acc"]
    assert np.allclose(
        pt_res["horizons"]["T64"]["quarter_nll_nats"],
        jax_res["horizons"]["T64"]["quarter_nll_nats"],
        atol=1e-3,
    )
    assert len(jax_res["clock_hierarchy"]) == 2
    assert pt_res["clock_hierarchy"] == jax_res["clock_hierarchy"]

