"""Tests for `train_jax_tpu_scale.py`: 4-arm full-transformer PyTorch <-> JAX parity, remat, resume, & RULER bridge."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from state_gated_rope.gqa_v21 import GQAScaleConfig, GQAScaleTransformer
from state_gated_rope.jax_gqa_v21 import _SPLASH_KERNEL_CACHE, tpu_splash_gqa_attention
from train_gqa_scale import TrainRunPreset, evaluate_gqa_ruler_and_clocks, get_preset
from train_jax_tpu_scale import (
    copy_jax_params_into_pytorch_transformer,
    count_jax_parameters,
    evaluate_jax_gqa_ruler_and_clocks,
    jax_transformer_forward,
    jax_transformer_token_nll,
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
    probed = out2["frozen_clock_probed_ruler"]
    assert probed["max_clock_param_drift"] == 0.0
    assert probed["total_frozen_clock_params"] > 0
    assert "mean_clock_activation_drift" in probed
    assert "T64" in probed["horizons"]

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


def test_jax_irope_3to1_gqa_pytorch_parity() -> None:
    """Verify PyTorch <-> JAX exact forward/loss/grad parity for 3:1 RoPE:NoPE (`irope_3to1_gqa`)."""
    torch.manual_seed(515)
    cfg = GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=4, base_d_ff=512, d_gate=16)
    pt_m = GQAScaleTransformer(cfg, arm="irope_3to1_gqa").float()
    spec, jax_p = pytorch_transformer_to_jax_params(pt_m, use_pallas_splash=False)
    assert count_jax_parameters(jax_p) == pt_m.count_parameters()
    assert spec.layer_arms == ("standard_gqa_rope", "standard_gqa_rope", "standard_gqa_rope", "standard_gqa_nope")

    x_np = np.random.default_rng(19).integers(5, 110, size=(2, 16), dtype=np.int64)
    y_np = np.roll(x_np, -1, axis=1)
    pt_lg, pt_loss, _ = pt_m(torch.from_numpy(x_np), targets=torch.from_numpy(y_np))
    assert pt_loss is not None
    pt_loss.backward()

    def _j_loss(p):
        lg, loss = jax_transformer_forward(spec, p, jnp.asarray(x_np, dtype=jnp.int32), jnp.asarray(y_np, dtype=jnp.int32))
        return loss, lg

    (j_loss, j_lg), j_grads = jax.value_and_grad(_j_loss, has_aux=True)(jax_p)
    assert abs(float(j_loss) - float(pt_loss.item())) < 1e-5
    assert float(np.max(np.abs(np.asarray(j_lg) - pt_lg.detach().numpy()))) < 1e-4
    # Check NoPE layer 3 QKV grad parity specifically
    g_pt_l3 = pt_m.blocks[3].attn.qkv.weight.grad.detach().numpy().T
    g_j_l3 = np.asarray(j_grads["blocks"][3]["attn"]["w_qkv"])
    assert float(np.max(np.abs(g_j_l3 - g_pt_l3))) < 1e-4


def test_jax_chunked_nll_splash_cache_and_pt_model_none_export() -> None:
    """Verify `pt_model=None` export on all 5 arms (incl. non-uniform `d_ff`), chunked CE on odd `T=25`, and Splash cache hits."""
    cfg = GQAScaleConfig(
        vocab_size=128,
        d_model=512,
        n_heads=4,
        n_kv_heads=4,
        n_layers=4,
        base_d_ff=512,
        d_gate=32,
        param_match=True,
    )
    rng = np.random.default_rng(77)
    x_np = rng.integers(3, 120, size=(2, 25), dtype=np.int64)
    y_np = rng.integers(3, 120, size=(2, 25), dtype=np.int64)

    for arm in ("standard_gqa_rope", "irope_3to1_gqa", "fox_dekker_gqa", "split_ema2_linear_gqa", "helical_gqa_v21"):
        torch.manual_seed(101)
        pt_orig = GQAScaleTransformer(cfg, arm=arm).float().eval()
        spec, jp = pytorch_transformer_to_jax_params(pt_orig, use_pallas_splash=False)
        pt_exported = copy_jax_params_into_pytorch_transformer(spec, jp, pt_model=None).float().eval()
        assert pt_exported.cfg.base_d_ff == cfg.base_d_ff
        with torch.no_grad():
            lg_orig, _, _ = pt_orig(torch.from_numpy(x_np), targets=torch.from_numpy(y_np))
            lg_exp, _, _ = pt_exported(torch.from_numpy(x_np), targets=torch.from_numpy(y_np))
        assert torch.equal(lg_orig, lg_exp), f"pt_model=None export mismatch for arm={arm}"

        if arm == "helical_gqa_v21":
            x_j = jnp.asarray(x_np, dtype=jnp.int32)
            y_j = jnp.asarray(y_np, dtype=jnp.int32)
            _, ref_loss = jax_transformer_forward(spec, jp, x_j, targets=y_j, compute_dtype=jnp.float32)
            ref_g = jax.grad(lambda p: jax_transformer_forward(spec, p, x_j, targets=y_j, compute_dtype=jnp.float32)[1])(jp)
            for remat in (False, True):
                chunk_loss, chunk_g = jax.value_and_grad(
                    lambda p: jnp.mean(
                        jax_transformer_token_nll(
                            spec,
                            p,
                            x_j,
                            y_j,
                            compute_dtype=jnp.float32,
                            remat_blocks=remat,
                            ce_chunk_size=8,
                        )
                    )
                )(jp)
                assert abs(float(chunk_loss) - float(ref_loss)) < 1e-5
                max_g_diff = max(
                    float(jnp.max(jnp.abs(ga - gb)))
                    for ga, gb in zip(jax.tree_util.tree_leaves(chunk_g), jax.tree_util.tree_leaves(ref_g))
                )
                assert max_g_diff < 1e-5

    # Splash kernel cache hit across two distinct `@jax.jit` traces with is_eval=True
    q = jax.random.normal(jax.random.PRNGKey(10), (1, 128, 4, 128), dtype=jnp.float32) * 0.2
    k = jax.random.normal(jax.random.PRNGKey(11), (1, 128, 2, 128), dtype=jnp.float32) * 0.2
    v = jax.random.normal(jax.random.PRNGKey(12), (1, 128, 2, 128), dtype=jnp.float32) * 0.2
    ref_sp = jax.nn.dot_product_attention(q, k, v, is_causal=True)
    cache_key = (128, 128, 4, True, True)
    _SPLASH_KERNEL_CACHE.pop(cache_key, None)
    size_before = len(_SPLASH_KERNEL_CACHE)

    @jax.jit
    def _jit_sp1(qq, kk, vv):
        return tpu_splash_gqa_attention(qq, kk, vv, mesh=None, interpret=True, is_eval=True)

    @jax.jit
    def _jit_sp2(qq, kk, vv):
        return tpu_splash_gqa_attention(qq, kk, vv, mesh=None, interpret=True, is_eval=True)

    o1 = _jit_sp1(q, k, v)
    assert len(_SPLASH_KERNEL_CACHE) == size_before + 1
    assert cache_key in _SPLASH_KERNEL_CACHE
    o2 = _jit_sp2(q, k, v)
    assert len(_SPLASH_KERNEL_CACHE) == size_before + 1
    assert float(jnp.max(jnp.abs(o1 - ref_sp))) < 1e-5
    assert float(jnp.max(jnp.abs(o2 - ref_sp))) < 1e-5


def test_direct_sharded_init_resume_and_frozen_probe_zero_clock_drift_mesh(tmp_path: Path) -> None:
    """Verify zero-memory eval_shape sharded init/resume and multi-device Mesh probe drift for clockless & helical arms."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from train_jax_tpu_scale import (
        build_fsdp_shardings_for_pytree,
        build_jax_transformer_spec,
        init_adamw_state,
        init_jax_transformer_params,
        load_jax_checkpoint_if_exists,
        run_frozen_clock_jax_gqa_ruler_probe,
        save_atomic_jax_checkpoint,
    )

    cfg = GQAScaleConfig(
        vocab_size=128,
        d_model=256,
        n_heads=2,
        n_kv_heads=2,
        n_layers=4,
        base_d_ff=256,
        d_gate=16,
        rope_base=500_000.0,
        param_match=True,
    )
    preset = TrainRunPreset(
        name="mini_smoke",
        model_cfg=cfg,
        seq_len=64,
        global_batch_seqs=2,
        micro_batch_seqs=2,
        total_tokens=256,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
    )
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("data", "fsdp"))
    rep_sharding = NamedSharding(mesh, P())
    rng = np.random.default_rng(123)
    filler = rng.integers(3, 100, size=256, dtype=np.int32)
    val = rng.integers(3, 100, size=256, dtype=np.int32)

    for arm in ("standard_gqa_rope", "irope_3to1_gqa", "helical_gqa_v21"):
        spec = build_jax_transformer_spec(cfg, arm, use_pallas_splash=False)
        abstract_p = jax.eval_shape(lambda: init_jax_transformer_params(spec, seed=3))
        p_sh = build_fsdp_shardings_for_pytree(abstract_p, mesh)
        o_sh = {"count": rep_sharding, "m": p_sh, "v": p_sh}

        params = jax.jit(lambda: init_jax_transformer_params(spec, seed=3), out_shardings=p_sh)()
        opt = jax.jit(init_adamw_state, out_shardings=o_sh)(params)
        opt["count"] = jax.device_put(jnp.array(5, dtype=jnp.int32), rep_sharding)

        ckpt_base = tmp_path / f"{arm}_ckpt"
        p_npz = save_atomic_jax_checkpoint(ckpt_base, spec, preset, params, opt, step=5, tokens_seen=640)
        assert p_npz.exists()
        p_loaded, o_loaded, st, tok = load_jax_checkpoint_if_exists(
            ckpt_base, abstract_p, template_opt=None, param_shardings=p_sh, opt_shardings=o_sh
        )
        assert p_loaded is not None and o_loaded is not None
        assert st == 5 and tok == 640
        for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(p_loaded)):
            assert np.array_equal(np.asarray(a), np.asarray(b))
            assert b.sharding == a.sharding

        # Atomic overwrite step 5 -> step 6 cleans up old step-5 .npz, and torn meta step mismatch must fail loudly
        if arm == "helical_gqa_v21":
            import json as _json
            opt6 = {**opt, "count": jax.device_put(jnp.array(6, dtype=jnp.int32), rep_sharding)}
            p_npz6 = save_atomic_jax_checkpoint(ckpt_base, spec, preset, params, opt6, step=6, tokens_seen=768)
            assert p_npz6.exists() and not p_npz.exists()
            meta_p = ckpt_base.with_suffix(".meta.json")
            meta_obj = _json.loads(meta_p.read_text(encoding="utf-8"))
            meta_obj["step"] = 5
            meta_p.write_text(_json.dumps(meta_obj), encoding="utf-8")
            with pytest.raises(RuntimeError, match="opt__count"):
                load_jax_checkpoint_if_exists(
                    ckpt_base, abstract_p, template_opt=None, param_shardings=p_sh, opt_shardings=o_sh
                )
            p_npz6.unlink()
            with pytest.raises(FileNotFoundError, match="missing archive"):
                load_jax_checkpoint_if_exists(
                    ckpt_base, abstract_p, template_opt=None, param_shardings=p_sh, opt_shardings=o_sh
                )

        res = run_frozen_clock_jax_gqa_ruler_probe(
            spec=spec,
            params=p_loaded,
            train_filler_tokens=filler,
            val_tokens=val,
            probe_seq_len=64,
            seq_lengths=(64,),
            probe_steps=1,
            probe_batch_size=2,
            n_eval=2,
            eval_batch_size=2,
            compute_dtype=jnp.float32,
            mesh=mesh,
        )
        assert res["max_clock_param_drift"] == 0.0

    # Verify param_match=False roundtrips cleanly through copy_jax_params_into_pytorch_transformer(..., pt_model=None)
    cfg_unmatched = GQAScaleConfig(
        vocab_size=128, d_model=256, n_heads=2, n_kv_heads=2, n_layers=2, base_d_ff=256, d_gate=16, param_match=False
    )
    pt_unm = GQAScaleTransformer(cfg_unmatched, arm="helical_gqa_v21").float().eval()
    spec_unm, jp_unm = pytorch_transformer_to_jax_params(pt_unm, use_pallas_splash=False)
    pt_exp = copy_jax_params_into_pytorch_transformer(spec_unm, jp_unm, pt_model=None).float().eval()
    assert pt_exp.cfg.param_match is False and pt_exp.layer_dffs == pt_unm.layer_dffs




