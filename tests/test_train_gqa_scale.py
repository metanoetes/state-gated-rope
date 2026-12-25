"""Unit and integration tests for `train_gqa_scale.py` (350M/1.2B DDP trainer, resume, & RULER evals)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from state_gated_rope.gqa_v21 import GQAScaleConfig, GQAScaleTransformer
from train_gqa_scale import (
    GPT2_RULER_CUE_ASSIGN,
    GPT2_RULER_CUE_QUERY,
    GPT2_RULER_VAL_TOKENS,
    GPT2_RULER_VAR_TOKENS,
    SequentialShardedTokenDataset,
    TrainRunPreset,
    build_ruler_variable_tracking_batch,
    freeze_gqa_clock_parameters,
    get_preset,
    resolve_ruler_token_pools,
    run_training,
)


def test_sequential_sharded_dataset_strictly_disjoint_across_ranks_and_steps() -> None:
    tokens = np.arange(0, 4096, dtype=np.uint16)
    ds = SequentialShardedTokenDataset(tokens, seq_len=16)

    seen_starts: set[int] = set()
    for step in range(4):
        for rank in range(2):
            for accum_idx in range(2):
                xs, ys = ds.fetch_microbatch_numpy(
                    global_step=step,
                    global_batch_seqs=8,
                    rank=rank,
                    world_size=2,
                    accum_idx=accum_idx,
                    micro_batch_seqs=2,
                )
                assert xs.shape == (2, 16) and ys.shape == (2, 16)
                assert np.array_equal(xs[:, 1:], ys[:, :-1])
                for b in range(2):
                    s0 = int(xs[b, 0])
                    assert s0 not in seen_starts, f"Overlapping sequence start {s0}!"
                    seen_starts.add(s0)
    assert len(seen_starts) == 4 * 8


def test_freeze_gqa_clock_parameters_zeros_u_rows_and_preserves_qkv_grads() -> None:
    cfg = GQAScaleConfig(vocab_size=128, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=512, d_gate=16)
    model = GQAScaleTransformer(cfg, arm="helical_gqa_v21")
    info = freeze_gqa_clock_parameters(model)
    assert info["frozen_clock_params"] > 0

    snap_u = [blk.attn.qkvu.weight.detach()[blk.attn.qkv_dim :, :].clone() for blk in model.blocks]
    snap_eps = [blk.attn.eps_logit.detach().clone() for blk in model.blocks]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x = torch.randint(1, 100, (2, 16))
    _, loss, _ = model(x, targets=x)
    assert loss is not None
    loss.backward()
    for blk in model.blocks:
        g = blk.attn.qkvu.weight.grad
        assert g is not None
        assert g[: blk.attn.qkv_dim, :].abs().max().item() > 0.0
        assert g[blk.attn.qkv_dim :, :].abs().max().item() == 0.0
    opt.step()

    for li, blk in enumerate(model.blocks):
        assert torch.equal(blk.attn.qkvu.weight.detach()[blk.attn.qkv_dim :, :], snap_u[li])
        assert torch.equal(blk.attn.eps_logit.detach(), snap_eps[li])


def test_ruler_variable_tracking_generator_and_end_to_end_smoke_resume(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    train_arr = rng.integers(5, 180, size=16384, dtype=np.uint16)
    val_arr = rng.integers(5, 180, size=16384, dtype=np.uint16)

    # 1. Verify RULER batch generator contracts (overwritten target != stale first value across multi-hop overwrites!)
    x_ov, y_ov, st_ov = build_ruler_variable_tracking_batch(
        filler_tokens=val_arr,
        var_tokens=list(range(200, 208)),
        val_tokens=list(range(210, 222)),
        cue_assign=230,
        cue_query=231,
        batch_size=64,
        seq_len=256,
        n_vars=8,
        n_hops_or_overwrites=24,
        query_mode="overwritten",
        rng=rng,
    )
    assert x_ov.shape == (64, 256)
    assert (y_ov != st_ov).all(), "Overwritten variable cycled back to init_val!"
    # Query suffix must align with `[cue_query, var, cue_assign]` so unprobed causal LMs predict `val` directly
    assert (x_ov[:, -3] == 231).all() and (x_ov[:, -1] == 230).all()

    # Verify IsoFLOP 6.2B preset has distinct name so it cannot collide with 8.0B stage1_350m checkpoints
    p_iso = get_preset("stage1_350m_isoflop_6p2b")
    assert p_iso.name == "stage1_350m_isoflop_6p2b" and p_iso.total_tokens == 6_200_000_000

    # Verify GPT-2 BPE 50304 pool strictly avoids <|endoftext|> (50256) and untrained padding slots (50257..50303)
    bpe_vars, bpe_vals, bpe_eq, bpe_nl = resolve_ruler_token_pools(50304)
    all_bpe_ruler = [*bpe_vars, *bpe_vals, bpe_eq, bpe_nl]
    assert len(set(all_bpe_ruler)) == 8 + 12 + 2
    assert max(all_bpe_ruler) < 50256 and min(all_bpe_ruler) >= 0
    assert tuple(bpe_vars) == GPT2_RULER_VAR_TOKENS and tuple(bpe_vals) == GPT2_RULER_VAL_TOKENS
    assert bpe_eq == GPT2_RULER_CUE_ASSIGN and bpe_nl == GPT2_RULER_CUE_QUERY

    x_un, y_un, st_un = build_ruler_variable_tracking_batch(
        filler_tokens=val_arr,
        var_tokens=list(range(200, 208)),
        val_tokens=list(range(210, 222)),
        cue_assign=230,
        cue_query=231,
        batch_size=8,
        seq_len=128,
        n_vars=6,
        n_hops_or_overwrites=6,
        query_mode="untouched",
        rng=rng,
    )
    assert torch.equal(y_un, st_un)

    # 2. End-to-end training + checkpoint save + resume + zero-shot RULER & clock evaluation
    preset_part1 = get_preset("mini_smoke", total_tokens_override=512)  # 2 steps (4 * 64 = 256 tok/step)
    out1 = run_training(
        preset=preset_part1,
        arm="split_ema2_linear_gqa",
        train_tokens=train_arr,
        val_prose_tokens=val_arr,
        val_code_tokens=val_arr,
        out_dir=tmp_path,
        seed=7,
        use_compile=False,
        eval_interval=1,
        ckpt_interval=1,
        eval_ruler=False,
        device_override="cpu",
    )
    assert out1["total_steps"] == 2 and len(out1["history"]) == 2

    # Resume from step 2 -> step 3 and run RULER eval
    preset_part2 = get_preset("mini_smoke", total_tokens_override=768)  # 3 steps total -> runs 1 resumed step
    out2 = run_training(
        preset=preset_part2,
        arm="split_ema2_linear_gqa",
        train_tokens=train_arr,
        val_prose_tokens=val_arr,
        val_code_tokens=val_arr,
        out_dir=tmp_path,
        seed=7,
        use_compile=False,
        eval_interval=1,
        ckpt_interval=1,
        eval_ruler=True,
        device_override="cpu",
    )
    assert out2["total_steps"] == 3 and len(out2["history"]) == 1
    assert out2["history"][0]["step"] == 3
    ruler = out2["zero_shot_ruler"]
    assert "T64" in ruler["horizons"] and "T128" in ruler["horizons"]
    assert len(ruler["clock_hierarchy"]) == 4
    probed = out2["frozen_clock_probed_ruler"]
    assert probed["max_clock_param_drift"] == 0.0
    assert probed["lm_anchor_weight"] == 0.5
    assert "mean_clock_activation_drift" in probed
    assert probed["frozen_clock_params"] > 0
    assert "T64" in probed["horizons"] and "T128" in probed["horizons"]

    # 3. Non-smoke runs must fail fast on undersized shards to enforce zero token repetition
    non_smoke_tiny = TrainRunPreset(
        name="stage1_zero_rep_guard_check",
        model_cfg=preset_part1.model_cfg,
        seq_len=64,
        global_batch_seqs=4,
        micro_batch_seqs=2,
        total_tokens=32_768,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
    )
    with pytest.raises(ValueError, match="Zero-repetition violation"):
        run_training(
            preset=non_smoke_tiny,
            arm="standard_gqa_rope",
            train_tokens=train_arr,
            val_prose_tokens=val_arr,
            val_code_tokens=None,
            out_dir=tmp_path / "guard",
            use_compile=False,
            device_override="cpu",
        )


def test_sequential_sharded_dataset_exact_size_no_final_wrap() -> None:
    """Verify exact-sized shard (total_steps * tokens_per_step + 1) reaches final slice without wrapping to 0."""
    T, gbs, steps = 64, 4, 10
    arr = np.arange(steps * gbs * T + 1, dtype=np.uint16)
    ds = SequentialShardedTokenDataset(arr, seq_len=T)
    xs, ys = ds.fetch_microbatch_numpy(
        global_step=steps - 1, global_batch_seqs=gbs, rank=0, world_size=1, accum_idx=0, micro_batch_seqs=gbs
    )
    expected_starts = [((steps - 1) * gbs + bi) * T for bi in range(gbs)]
    assert [int(xs[bi, 0]) for bi in range(gbs)] == expected_starts
    assert int(ys[-1, -1]) == steps * gbs * T

    # Verify stage1_350m_isoflop_6p2b honors total_tokens_override instead of silently hardcoding 6.2B
    assert get_preset("stage1_350m_isoflop_6p2b").total_tokens == 6_200_000_000
    assert get_preset("stage1_350m_isoflop_6p2b", total_tokens_override=123_456).total_tokens == 123_456


