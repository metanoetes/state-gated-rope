"""Full 24-Layer JAX / TPU (`v5e-64` & `v4-64`) GQA Chinchilla Scaling Runner & PyTorch Checkpoint Bridge.

Implements the complete Google TPU Research Cloud (TRC) training harness for `SCALING_PLAN_350M_1P3B.md`,
reusing the exact presets, sequential zero-repetition `uint16` shard streamer, cosine schedule, and
zero-shot `4k -> 64k` `RULER` evaluation suite from `train_gqa_scale.py`:

1. **Exact 4-Arm Full-Transformer Parity (`< 1e-4` Forward, Loss & Gradients vs. PyTorch `GQAScaleTransformer`):**
   Covers `standard_gqa_rope`, `fox_dekker_gqa`, `split_ema2_linear_gqa`, and `helical_gqa_v21` with
   identical 16-aligned per-layer SwiGLU `d_ff` (`compute_gqa_matched_layer_dffs`), RMSNorm (`eps=1e-6`),
   tied token embeddings, and Pallas `splash_attention` dispatch on TPU (`T % 128 == 0`).
2. **Pure-JAX Decoupled AdamW (`betas=(0.9, 0.95)`), Selective 2D Weight Decay, & Block Rematerialization:**
   Zero external optimizer dependencies (`optax`-free); applies weight decay strictly to 2D non-embedding,
   non-norm matrices (`w_qkv`, `w_qkvu`, `w_o`, `w_gate_up`, `w_down`), clips global gradient norm (`1.0`),
   and supports `jax.checkpoint` per block (`--remat`) for `bf16` `350M` / `1.2B` / `2.8B` runs in TPU HBM.
3. **2D TPU `('data', 'fsdp')` `NamedSharding` + Preemptible Atomic Resume + Lossless `.pt` Export:**
   Shards 2D weights across `fsdp` and global batches across `data` on multi-chip TPU slices, persists
   atomic step-resumable `.npz` checkpoints, and exports lossless PyTorch `.pt` checkpoints compatible
   with `train_gqa_scale.py` (`evaluate_gqa_ruler_and_clocks`).

Usage (Google TRC `TPU v5e-64` / `v4-64` VM or local CPU verification):
  python3 train_jax_tpu_scale.py --preset stage1_350m --arm helical_gqa_v21 \\
      --data-dir /data/sgr_mix --out-dir /checkpoints/tpu_stage1_350m_helical --remat --eval-ruler
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import torch

from state_gated_rope.gqa_v21 import (
    GQAScaleConfig,
    GQAScaleTransformer,
    HelicalStateGatedGQA,
    StandardRoPEGQA,
    compute_gqa_matched_layer_dffs,
    resolve_gqa_layer_arm,
)
from state_gated_rope.jax_gqa_v21 import (
    HAS_TPU_SPLASH,
    JaxHelicalGQAConfig,
    create_tpu_fsdp_mesh,
    init_jax_helical_gqa_params,
    jax_helical_gqa_forward,
    pytorch_helical_gqa_to_jax_params,
    tpu_splash_gqa_attention,
)
from train_gqa_scale import (
    SequentialShardedTokenDataset,
    TrainRunPreset,
    VALID_GQA_ARMS,
    build_ruler_variable_tracking_batch,
    get_preset,
    resolve_ruler_token_pools,
)


def maybe_initialize_jax_distributed() -> None:
    """Initialize multi-host JAX runtime on multi-worker Cloud TPU pods (`TPU v5e-64` / `v4-64`) when present."""
    is_init_fn = getattr(jax.distributed, "is_initialized", None)
    if callable(is_init_fn) and is_init_fn():
        return
    multihost_env_keys = (
        "JAX_COORDINATOR_ADDRESS",
        "MEGASCALE_COORDINATOR_ADDRESS",
        "CLOUD_TPU_TASK_ID",
        "TPU_WORKER_ID",
    )
    if any(os.environ.get(k) for k in multihost_env_keys):
        jax.distributed.initialize()


def resolve_train_shard_path(data_dir: Path) -> Path:
    """Resolve `train_mixed.bin` (from `train_gqa_scale.py --prepare-data`) with fallback to `train.bin`."""
    mixed = data_dir / "train_mixed.bin"
    if mixed.exists():
        return mixed
    legacy = data_dir / "train.bin"
    if legacy.exists():
        return legacy
    raise FileNotFoundError(
        f"Neither {mixed} nor {legacy} exists; run `python3 train_gqa_scale.py --prepare-data --data-dir {data_dir}` first."
    )


def cosine_lr_step(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return peak_lr
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# 1. JAX Full-Transformer Model (`standard_gqa_rope` + All Helical GQA Arms)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JaxTransformerSpec:
    vocab_size: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    n_layers: int
    d_gate: int
    rope_base: float
    arm: str
    layer_dffs: Tuple[int, ...]
    layer_arms: Tuple[str, ...]
    layer_attn_cfgs: Tuple[Optional[JaxHelicalGQAConfig], ...]
    use_pallas_splash: bool = True


def build_jax_transformer_spec(
    cfg: GQAScaleConfig,
    arm: str,
    scan_backend: str = "chunked_mxu",
    use_pallas_splash: bool = True,
) -> JaxTransformerSpec:
    if arm not in VALID_GQA_ARMS:
        raise ValueError(f"Unknown GQA arm {arm!r}; expected one of {VALID_GQA_ARMS}")
    layer_dffs = tuple(compute_gqa_matched_layer_dffs(cfg, arm))
    layer_arms = tuple(resolve_gqa_layer_arm(arm, li) for li in range(cfg.n_layers))
    attn_cfgs: List[Optional[JaxHelicalGQAConfig]] = []
    for l_arm in layer_arms:
        if l_arm == "standard_gqa_rope":
            attn_cfgs.append(None)
        else:
            cmode = "ema" if l_arm == "helical_gqa_v21" else ("linear" if l_arm == "linear_gqa_v21" else "fox")
            attn_cfgs.append(
                JaxHelicalGQAConfig(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    d_gate=cfg.d_gate,
                    rope_base=cfg.rope_base,
                    clock_mode=cmode,
                    split_bf16=True,
                    scan_backend=scan_backend,
                    use_pallas_splash=use_pallas_splash,
                )
            )
    return JaxTransformerSpec(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        n_layers=cfg.n_layers,
        d_gate=cfg.d_gate,
        rope_base=cfg.rope_base,
        arm=arm,
        layer_dffs=layer_dffs,
        layer_arms=layer_arms,
        layer_attn_cfgs=tuple(attn_cfgs),
        use_pallas_splash=use_pallas_splash,
    )


def init_jax_transformer_params(spec: JaxTransformerSpec, seed: int = 0) -> Dict[str, Any]:
    """Initialize full `GQAScaleTransformer` JAX pytree with residual `1/sqrt(2*L)` scaling matching PyTorch."""
    key = jax.random.PRNGKey(seed)
    key, k_emb = jax.random.split(key)
    std = 0.02
    res_std = std / math.sqrt(2.0 * spec.n_layers)

    tok_emb = jax.random.normal(k_emb, (spec.vocab_size, spec.d_model), dtype=jnp.float32) * std
    blocks: List[Dict[str, Any]] = []

    for li in range(spec.n_layers):
        key, k_attn, k_gu, k_dn = jax.random.split(key, 4)
        dff = spec.layer_dffs[li]
        acfg = spec.layer_attn_cfgs[li]
        if acfg is None:
            k1, k2 = jax.random.split(k_attn, 2)
            qkv_dim = 128 * (spec.n_heads + 2 * spec.n_kv_heads)
            attn_params: Dict[str, jax.Array] = {
                "w_qkv": jax.random.normal(k1, (spec.d_model, qkv_dim), dtype=jnp.float32) * std,
                "w_o": jax.random.normal(k2, (spec.d_model, spec.d_model), dtype=jnp.float32) * res_std,
            }
        else:
            attn_params = init_jax_helical_gqa_params(acfg, k_attn)
            # Match GQAScaleTransformer._init_weights residual projection std
            _, k_wo = jax.random.split(k_attn)
            attn_params["w_o"] = jax.random.normal(k_wo, (spec.d_model, spec.d_model), dtype=jnp.float32) * res_std

        blocks.append(
            {
                "norm1": jnp.ones((spec.d_model,), dtype=jnp.float32),
                "attn": attn_params,
                "norm2": jnp.ones((spec.d_model,), dtype=jnp.float32),
                "w_gate_up": jax.random.normal(k_gu, (spec.d_model, 2 * dff), dtype=jnp.float32) * std,
                "w_down": jax.random.normal(k_dn, (dff, spec.d_model), dtype=jnp.float32) * res_std,
            }
        )

    return {
        "tok_emb": tok_emb,
        "blocks": blocks,
        "final_norm": jnp.ones((spec.d_model,), dtype=jnp.float32),
    }


def count_jax_parameters(params: Dict[str, Any]) -> int:
    return int(sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(params)))


def _jax_rmsnorm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return normed.astype(x.dtype) * weight.astype(x.dtype)


def _jax_standard_gqa_rope_forward(
    spec: JaxTransformerSpec,
    attn_params: Dict[str, jax.Array],
    x: jax.Array,
    mesh: Optional[Mesh] = None,
) -> jax.Array:
    B, T, D = x.shape
    Hq, Hk = spec.n_heads, spec.n_kv_heads
    proj_prec = jax.lax.Precision.HIGHEST if x.dtype == jnp.float32 else jax.lax.Precision.DEFAULT

    qkv = jnp.matmul(x, attn_params["w_qkv"].astype(x.dtype), precision=proj_prec)
    q_end = 128 * Hq
    k_end = q_end + 128 * Hk
    q_raw = qkv[:, :, :q_end].reshape(B, T, Hq, 64, 2).astype(jnp.float32)
    k_raw = qkv[:, :, q_end:k_end].reshape(B, T, Hk, 64, 2).astype(jnp.float32)
    v_bthd = qkv[:, :, k_end:].reshape(B, T, Hk, 128)

    inv_freq = 1.0 / (spec.rope_base ** (jnp.arange(0, 128, 2, dtype=jnp.float32) / 128.0))
    pos = jnp.arange(T, dtype=jnp.float32)[None, :, None, None]
    phi = pos * inv_freq[None, None, None, :]
    cos_p = jnp.cos(phi)
    sin_p = jnp.sin(phi)

    q_rot = jnp.stack(
        [q_raw[..., 0] * cos_p - q_raw[..., 1] * sin_p, q_raw[..., 0] * sin_p + q_raw[..., 1] * cos_p],
        axis=-1,
    ).reshape(B, T, Hq, 128).astype(x.dtype)
    k_rot = jnp.stack(
        [k_raw[..., 0] * cos_p - k_raw[..., 1] * sin_p, k_raw[..., 0] * sin_p + k_raw[..., 1] * cos_p],
        axis=-1,
    ).reshape(B, T, Hk, 128).astype(x.dtype)

    if (
        spec.use_pallas_splash
        and HAS_TPU_SPLASH
        and jax.default_backend() == "tpu"
        and (T >= 128 and T % 128 == 0)
    ):
        attn_out = tpu_splash_gqa_attention(q_rot, k_rot, v_bthd, mesh=mesh)
    else:
        attn_out = jax.nn.dot_product_attention(q_rot, k_rot, v_bthd, is_causal=True)

    return jnp.matmul(attn_out.reshape(B, T, D), attn_params["w_o"].astype(x.dtype), precision=proj_prec)


def _jax_block_forward(
    spec: JaxTransformerSpec,
    layer_idx: int,
    blk_params: Dict[str, Any],
    x: jax.Array,
    mesh: Optional[Mesh] = None,
) -> jax.Array:
    proj_prec = jax.lax.Precision.HIGHEST if x.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    h1 = _jax_rmsnorm(x, blk_params["norm1"])
    acfg = spec.layer_attn_cfgs[layer_idx]
    if acfg is None:
        a_out = _jax_standard_gqa_rope_forward(spec, blk_params["attn"], h1, mesh=mesh)
    else:
        a_out, _ = jax_helical_gqa_forward(acfg, blk_params["attn"], h1, return_diagnostics=False, mesh=mesh)
    x = x + a_out

    h2 = _jax_rmsnorm(x, blk_params["norm2"])
    gu = jnp.matmul(h2, blk_params["w_gate_up"].astype(x.dtype), precision=proj_prec)
    g_part, u_part = jnp.split(gu, 2, axis=-1)
    mlp_act = jax.nn.silu(g_part) * u_part
    x = x + jnp.matmul(mlp_act, blk_params["w_down"].astype(x.dtype), precision=proj_prec)
    return x


def jax_transformer_forward(
    spec: JaxTransformerSpec,
    params: Dict[str, Any],
    idx: jax.Array,
    targets: Optional[jax.Array] = None,
    compute_dtype: Any = jnp.float32,
    remat_blocks: bool = False,
    mesh: Optional[Mesh] = None,
) -> Tuple[jax.Array, Optional[jax.Array]]:
    """Full causal forward pass returning `(logits, cross_entropy_loss)` matching `GQAScaleTransformer.forward`."""
    tok_emb = params["tok_emb"].astype(compute_dtype)
    x = jnp.take(tok_emb, idx, axis=0)

    for li in range(spec.n_layers):
        blk_p = params["blocks"][li]
        if remat_blocks:
            step_fn = jax.checkpoint(lambda bp, xin, l_i=li: _jax_block_forward(spec, l_i, bp, xin, mesh=mesh))
            x = step_fn(blk_p, x)
        else:
            x = _jax_block_forward(spec, li, blk_p, x, mesh=mesh)

    x = _jax_rmsnorm(x, params["final_norm"])
    proj_prec = jax.lax.Precision.HIGHEST if compute_dtype == jnp.float32 else jax.lax.Precision.DEFAULT

    if targets is not None:
        logits = jnp.matmul(x, tok_emb.T, precision=proj_prec)
        logits_f32 = logits.astype(jnp.float32)
        log_probs = jax.nn.log_softmax(logits_f32, axis=-1)
        tgt_logp = jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
        loss = -jnp.mean(tgt_logp)
        return logits, loss

    last_logits = jnp.matmul(x[:, -1:, :], tok_emb.T, precision=proj_prec)
    return last_logits, None


# ---------------------------------------------------------------------------
# 2. Lossless Bidirectional PyTorch `GQAScaleTransformer` <-> JAX Bridge
# ---------------------------------------------------------------------------


def pytorch_transformer_to_jax_params(
    pt_model: GQAScaleTransformer,
    scan_backend: str = "chunked_mxu",
    use_pallas_splash: bool = True,
) -> Tuple[JaxTransformerSpec, Dict[str, Any]]:
    """Convert any PyTorch `GQAScaleTransformer` into `(JaxTransformerSpec, jax_params)` losslessly."""
    spec = build_jax_transformer_spec(
        pt_model.cfg,
        pt_model.arm,
        scan_backend=scan_backend,
        use_pallas_splash=use_pallas_splash,
    )
    tok_emb = jnp.asarray(pt_model.tok_emb.weight.detach().float().cpu().numpy())
    blocks: List[Dict[str, Any]] = []

    for blk in pt_model.blocks:
        if isinstance(blk.attn, StandardRoPEGQA):
            attn_p: Dict[str, jax.Array] = {
                "w_qkv": jnp.asarray(blk.attn.qkv.weight.detach().float().cpu().numpy().T),
                "w_o": jnp.asarray(blk.attn.o_proj.weight.detach().float().cpu().numpy().T),
            }
        elif isinstance(blk.attn, HelicalStateGatedGQA):
            _, attn_p = pytorch_helical_gqa_to_jax_params(blk.attn)
        else:
            raise TypeError(f"Unsupported attention block {type(blk.attn)}")

        blocks.append(
            {
                "norm1": jnp.asarray(blk.norm1.weight.detach().float().cpu().numpy()),
                "attn": attn_p,
                "norm2": jnp.asarray(blk.norm2.weight.detach().float().cpu().numpy()),
                "w_gate_up": jnp.asarray(blk.gate_up.weight.detach().float().cpu().numpy().T),
                "w_down": jnp.asarray(blk.down.weight.detach().float().cpu().numpy().T),
            }
        )

    final_norm = jnp.asarray(pt_model.final_norm.weight.detach().float().cpu().numpy())
    return spec, {"tok_emb": tok_emb, "blocks": blocks, "final_norm": final_norm}


def copy_jax_params_into_pytorch_transformer(
    spec: JaxTransformerSpec,
    jax_params: Dict[str, Any],
    pt_model: Optional[GQAScaleTransformer] = None,
) -> GQAScaleTransformer:
    """Materialize JAX parameters into a PyTorch `GQAScaleTransformer` for `RULER` evaluation or HF export."""
    cfg = GQAScaleConfig(
        vocab_size=spec.vocab_size,
        d_model=spec.d_model,
        n_heads=spec.n_heads,
        n_kv_heads=spec.n_kv_heads,
        n_layers=spec.n_layers,
        base_d_ff=spec.layer_dffs[0] if spec.arm == "standard_gqa_rope" else (
            pt_model.cfg.base_d_ff if pt_model is not None else spec.layer_dffs[0]
        ),
        d_gate=spec.d_gate,
        rope_base=spec.rope_base,
        param_match=True,
    )
    model = pt_model if pt_model is not None else GQAScaleTransformer(cfg, arm=spec.arm)
    def _to_torch(arr: Any, transpose: bool = False) -> torch.Tensor:
        np_arr = np.array(arr, dtype=np.float32, copy=True)
        return torch.from_numpy(np.ascontiguousarray(np_arr.T) if transpose else np_arr)

    with torch.no_grad():
        model.tok_emb.weight.copy_(_to_torch(jax_params["tok_emb"]))
        model.final_norm.weight.copy_(_to_torch(jax_params["final_norm"]))

        for li, blk in enumerate(model.blocks):
            jb = jax_params["blocks"][li]
            blk.norm1.weight.copy_(_to_torch(jb["norm1"]))
            blk.norm2.weight.copy_(_to_torch(jb["norm2"]))
            blk.gate_up.weight.copy_(_to_torch(jb["w_gate_up"], transpose=True))
            blk.down.weight.copy_(_to_torch(jb["w_down"], transpose=True))

            ja = jb["attn"]
            if isinstance(blk.attn, StandardRoPEGQA):
                blk.attn.qkv.weight.copy_(_to_torch(ja["w_qkv"], transpose=True))
                blk.attn.o_proj.weight.copy_(_to_torch(ja["w_o"], transpose=True))
            else:
                assert isinstance(blk.attn, HelicalStateGatedGQA)
                blk.attn.qkvu.weight.copy_(_to_torch(ja["w_qkvu"], transpose=True))
                blk.attn.o_proj.weight.copy_(_to_torch(ja["w_o"], transpose=True))
                for pname in ("gamma_logit", "alpha", "eps_logit", "gate_bias", "spiral_eta"):
                    if pname in ja and getattr(blk.attn, pname, None) is not None:
                        getattr(blk.attn, pname).copy_(_to_torch(ja[pname]))
    return model


# ---------------------------------------------------------------------------
# 3. Pure-JAX Decoupled AdamW (`betas=(0.9, 0.95)`) + 2D Weight Decay Mask
# ---------------------------------------------------------------------------


def build_weight_decay_mask(params: Dict[str, Any]) -> Dict[str, Any]:
    """Match `train_gqa_scale.build_optimizer`: apply weight decay strictly to 2D non-embedding, non-norm matrices."""
    blocks_mask: List[Dict[str, Any]] = []
    for jb in params["blocks"]:
        attn_mask = {k: (v.ndim >= 2) for k, v in jb["attn"].items()}
        blocks_mask.append(
            {
                "norm1": False,
                "attn": attn_mask,
                "norm2": False,
                "w_gate_up": True,
                "w_down": True,
            }
        )
    return {
        "tok_emb": False,
        "blocks": blocks_mask,
        "final_norm": False,
    }


def init_adamw_state(params: Dict[str, Any]) -> Dict[str, Any]:
    zeros = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params)
    return {
        "count": jnp.array(0, dtype=jnp.int32),
        "m": zeros,
        "v": jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params),
    }


def adamw_step(
    params: Dict[str, Any],
    opt_state: Dict[str, Any],
    grads: Dict[str, Any],
    wd_mask: Dict[str, Any],
    lr: jax.Array,
    weight_decay: float,
    grad_clip: float = 1.0,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
) -> Tuple[Dict[str, Any], Dict[str, Any], jax.Array]:
    grads_f32 = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32), grads)
    sq_sum = sum((jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads_f32)), jnp.array(0.0, dtype=jnp.float32))
    grad_norm = jnp.sqrt(sq_sum)
    clip_coef = jnp.minimum(1.0, grad_clip / (grad_norm + 1e-12))
    clipped_grads = jax.tree_util.tree_map(lambda g: g * clip_coef, grads_f32)

    new_count = opt_state["count"] + jnp.array(1, dtype=jnp.int32)
    m_new = jax.tree_util.tree_map(lambda m, g: beta1 * m + (1.0 - beta1) * g, opt_state["m"], clipped_grads)
    v_new = jax.tree_util.tree_map(lambda v, g: beta2 * v + (1.0 - beta2) * (g * g), opt_state["v"], clipped_grads)

    bc1 = 1.0 - (beta1 ** new_count.astype(jnp.float32))
    bc2 = 1.0 - (beta2 ** new_count.astype(jnp.float32))

    def _update_leaf(p: jax.Array, m: jax.Array, v: jax.Array, use_wd: bool) -> jax.Array:
        pf = p.astype(jnp.float32)
        m_hat = m / bc1
        v_hat = v / bc2
        upd = m_hat / (jnp.sqrt(v_hat) + eps)
        if use_wd:
            pf = pf * (1.0 - lr * weight_decay)
        return (pf - lr * upd).astype(p.dtype)

    new_params = jax.tree_util.tree_map(_update_leaf, params, m_new, v_new, wd_mask)
    return new_params, {"count": new_count, "m": m_new, "v": v_new}, grad_norm


# ---------------------------------------------------------------------------
# 4. 2D TPU FSDP Sharding & Atomic Step-Resumable Checkpoints
# ---------------------------------------------------------------------------


def _place_global_array(arr: jax.Array | np.ndarray, sharding: NamedSharding) -> jax.Array:
    """Place a deterministic global array across single-host or multi-host TPU pods safely."""
    if jax.process_count() == 1:
        return jax.device_put(arr, sharding)
    np_arr = np.asarray(arr)
    return jax.make_array_from_callback(np_arr.shape, sharding, lambda idx: np_arr[idx])


def _gather_pytree_to_host(tree: Any) -> Any:
    """Collectively gather a sharded JAX pytree across single-host or multi-host TPU pods."""
    if jax.process_count() == 1:
        return jax.device_get(tree)
    return jax.device_get(multihost_utils.process_allgather(tree, tiled=True))


def shard_pytree_for_tpu_fsdp(tree: Dict[str, Any], mesh: Mesh) -> Dict[str, Any]:
    """Place 2D weights across `fsdp` when divisible (sharding `tok_emb` on `d_model` to avoid `jnp.take` scatter-add reshard)."""
    fsdp_size = int(mesh.shape["fsdp"])

    def _place_with_path(path: Tuple[Any, ...], arr: jax.Array) -> jax.Array:
        is_tok_emb = any(getattr(k, "key", None) == "tok_emb" for k in path)
        if arr.ndim == 2 and fsdp_size > 1:
            if is_tok_emb and arr.shape[1] % fsdp_size == 0:
                spec = P(None, "fsdp")
            elif arr.shape[0] % fsdp_size == 0:
                spec = P("fsdp", None)
            elif arr.shape[1] % fsdp_size == 0:
                spec = P(None, "fsdp")
            else:
                spec = P()
        else:
            spec = P()
        return _place_global_array(arr, NamedSharding(mesh, spec))

    return jax.tree_util.tree_map_with_path(_place_with_path, tree)


def _flatten_state_for_npz(params: Dict[str, Any], opt_state: Dict[str, Any]) -> Dict[str, np.ndarray]:
    host_params = _gather_pytree_to_host(params)
    host_opt = _gather_pytree_to_host(opt_state)
    flat: Dict[str, np.ndarray] = {"opt__count": np.asarray(host_opt["count"])}
    for prefix, tree in (("p", host_params), ("m", host_opt["m"]), ("v", host_opt["v"])):
        flat[f"{prefix}__tok_emb"] = np.asarray(tree["tok_emb"])
        flat[f"{prefix}__final_norm"] = np.asarray(tree["final_norm"])
        for li, blk in enumerate(tree["blocks"]):
            flat[f"{prefix}__b{li}__norm1"] = np.asarray(blk["norm1"])
            flat[f"{prefix}__b{li}__norm2"] = np.asarray(blk["norm2"])
            flat[f"{prefix}__b{li}__w_gate_up"] = np.asarray(blk["w_gate_up"])
            flat[f"{prefix}__b{li}__w_down"] = np.asarray(blk["w_down"])
            for ak, av in blk["attn"].items():
                flat[f"{prefix}__b{li}__attn__{ak}"] = np.asarray(av)
    return flat


def _unflatten_state_from_npz(
    npz_data: Any,
    template_params: Dict[str, Any],
    template_opt: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    def _load_tree(prefix: str, tmpl: Dict[str, Any]) -> Dict[str, Any]:
        blocks: List[Dict[str, Any]] = []
        for li, tblk in enumerate(tmpl["blocks"]):
            attn = {ak: jnp.asarray(npz_data[f"{prefix}__b{li}__attn__{ak}"]) for ak in tblk["attn"]}
            blocks.append(
                {
                    "norm1": jnp.asarray(npz_data[f"{prefix}__b{li}__norm1"]),
                    "attn": attn,
                    "norm2": jnp.asarray(npz_data[f"{prefix}__b{li}__norm2"]),
                    "w_gate_up": jnp.asarray(npz_data[f"{prefix}__b{li}__w_gate_up"]),
                    "w_down": jnp.asarray(npz_data[f"{prefix}__b{li}__w_down"]),
                }
            )
        return {
            "tok_emb": jnp.asarray(npz_data[f"{prefix}__tok_emb"]),
            "blocks": blocks,
            "final_norm": jnp.asarray(npz_data[f"{prefix}__final_norm"]),
        }

    params = _load_tree("p", template_params)
    opt = {
        "count": jnp.asarray(npz_data["opt__count"], dtype=jnp.int32),
        "m": _load_tree("m", template_opt["m"]),
        "v": _load_tree("v", template_opt["v"]),
    }
    return params, opt


def save_atomic_jax_checkpoint(
    ckpt_base: Path,
    spec: JaxTransformerSpec,
    preset: TrainRunPreset,
    params: Dict[str, Any],
    opt_state: Dict[str, Any],
    step: int,
    tokens_seen: int,
) -> Path:
    arrays = _flatten_state_for_npz(params, opt_state)
    npz_path = ckpt_base.with_suffix(".npz")
    if jax.process_index() != 0:
        return npz_path
    ckpt_base.parent.mkdir(parents=True, exist_ok=True)
    meta_path = ckpt_base.with_suffix(".meta.json")
    tmp_npz = ckpt_base.with_suffix(".tmp.npz")
    tmp_meta = ckpt_base.with_suffix(".tmp.meta.json")

    with tmp_npz.open("wb") as f:
        np.savez(f, **arrays)
    meta = {
        "arm": spec.arm,
        "preset": preset.name,
        "cfg": asdict(preset.model_cfg),
        "layer_dffs": list(spec.layer_dffs),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
    }
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_npz, npz_path)
    os.replace(tmp_meta, meta_path)
    return npz_path


def load_jax_checkpoint_if_exists(
    ckpt_base: Path,
    template_params: Dict[str, Any],
    template_opt: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], int, int]:
    npz_path = ckpt_base.with_suffix(".npz")
    meta_path = ckpt_base.with_suffix(".meta.json")
    if not (npz_path.exists() and meta_path.exists()):
        return template_params, template_opt, 0, 0
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as data:
        params, opt = _unflatten_state_from_npz(data, template_params, template_opt)
    return params, opt, int(meta["step"]), int(meta["tokens_seen"])


def export_jax_params_to_pytorch_checkpoint(
    pt_ckpt_path: Path,
    spec: JaxTransformerSpec,
    preset: TrainRunPreset,
    params: Dict[str, Any],
    step: int,
    tokens_seen: int,
) -> GQAScaleTransformer:
    host_params = _gather_pytree_to_host(params)
    pt_stub = GQAScaleTransformer(preset.model_cfg, arm=spec.arm)
    pt_model = copy_jax_params_into_pytorch_transformer(spec, host_params, pt_model=pt_stub)
    if jax.process_index() == 0:
        pt_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = pt_ckpt_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "arm": spec.arm,
                "cfg": asdict(preset.model_cfg),
                "layer_dffs": list(spec.layer_dffs),
                "step": step,
                "tokens_seen": tokens_seen,
                "preset": preset.name,
                "model_state_dict": pt_model.state_dict(),
            },
            tmp_pt,
        )
        os.replace(tmp_pt, pt_ckpt_path)
    return pt_model


def evaluate_jax_gqa_ruler_and_clocks(
    spec: JaxTransformerSpec,
    params: Dict[str, Any],
    val_tokens: np.ndarray,
    seq_lengths: Sequence[int] = (4096, 16384, 32768, 65536),
    n_eval: int = 64,
    batch_size: int = 4,
    compute_dtype: Any = jnp.bfloat16,
    mesh: Optional[Mesh] = None,
) -> Dict[str, Any]:
    """Native `@jax.jit` TPU/XLA zero-shot RULER (`4k..64k`), on-device `Q1..Q4` NLL, and 24L clock hierarchy audit."""
    var_toks, val_toks, cue_assign, cue_query = resolve_ruler_token_pools(spec.vocab_size)
    pool_j = jnp.asarray(val_toks, dtype=jnp.int32)
    data_shards = int(mesh.shape["data"]) if (mesh is not None and "data" in mesh.axis_names) else 1
    batch_sharding = NamedSharding(mesh, P("data", None)) if (mesh is not None and data_shards > 1) else None

    def _place_eval_batch(arr_np: np.ndarray) -> Tuple[jax.Array, int]:
        orig_b = int(arr_np.shape[0])
        if batch_sharding is not None and orig_b % data_shards != 0:
            pad_b = data_shards - (orig_b % data_shards)
            padded = np.concatenate([arr_np, np.repeat(arr_np[-1:], pad_b, axis=0)], axis=0)
            return _place_global_array(padded.astype(np.int32), batch_sharding), orig_b
        j_arr = arr_np.astype(np.int32)
        if batch_sharding is not None:
            return _place_global_array(j_arr, batch_sharding), orig_b
        return jnp.asarray(j_arr, dtype=jnp.int32), orig_b

    @jax.jit
    def _predict_pool_tokens(p: Dict[str, Any], xb: jax.Array) -> jax.Array:
        last_lg, _ = jax_transformer_forward(
            spec, p, xb, targets=None, compute_dtype=compute_dtype, remat_blocks=False, mesh=mesh
        )
        pool_logits = jnp.take(last_lg[:, 0, :].astype(jnp.float32), pool_j, axis=-1)
        return jnp.take(pool_j, jnp.argmax(pool_logits, axis=-1), axis=0)

    @jax.jit
    def _quarter_token_nll(p: Dict[str, Any], xb: jax.Array, yb: jax.Array) -> jax.Array:
        lg, _ = jax_transformer_forward(
            spec, p, xb, targets=yb, compute_dtype=compute_dtype, remat_blocks=False, mesh=mesh
        )
        log_probs = jax.nn.log_softmax(lg.astype(jnp.float32), axis=-1)
        return -jnp.take_along_axis(log_probs, yb[..., None], axis=-1)[..., 0]  # (B, T) fp32

    results: Dict[str, Any] = {"horizons": {}, "clock_hierarchy": []}
    for T in seq_lengths:
        if len(val_tokens) <= T + 4:
            continue
        eff_bs = max(1, min(batch_size, 65536 // max(1, T)))
        n_batches = max(1, n_eval // eff_bs)
        rng = np.random.default_rng(2026 + T)

        h_metrics: Dict[str, Any] = {}
        for mode in ("niah", "overwritten", "untouched"):
            hit = 0
            stale_hit = 0
            tot = 0
            for bi in range(n_batches):
                depth = ((bi % 5) + 0.5) / 5.0 if mode == "niah" else None
                x_pt, y_pt, y_stale_pt = build_ruler_variable_tracking_batch(
                    filler_tokens=val_tokens,
                    var_tokens=var_toks,
                    val_tokens=val_toks,
                    cue_assign=cue_assign,
                    cue_query=cue_query,
                    batch_size=eff_bs,
                    seq_len=T,
                    n_vars=min(8, len(var_toks)),
                    n_hops_or_overwrites=max(8, T // 512),
                    query_mode=mode,
                    needle_depth_frac=depth,
                    rng=rng,
                    device="cpu",
                )
                xb_j, valid_b = _place_eval_batch(x_pt.numpy())
                preds_np = np.asarray(_gather_pytree_to_host(_predict_pool_tokens(params, xb_j)))[:valid_b]
                y_np = y_pt.numpy()
                st_np = y_stale_pt.numpy()
                hit += int(np.sum(preds_np == y_np))
                if mode == "overwritten":
                    stale_hit += int(np.sum(preds_np == st_np))
                tot += int(y_np.size)
            h_metrics[f"{mode}_acc"] = round(hit / max(1, tot), 4)
            if mode == "overwritten":
                h_metrics["overwritten_stale_err"] = round(stale_hit / max(1, tot), 4)

        q_sums = np.zeros(4, dtype=np.float64)
        q_cnts = np.zeros(4, dtype=np.int64)
        q_len = max(1, T // 4)
        max_chunks = min(max(1, n_eval // 2), (len(val_tokens) - 1) // T)
        for ci in range(0, max_chunks, eff_bs):
            ce = min(max_chunks, ci + eff_bs)
            xs = np.stack([val_tokens[c * T : (c + 1) * T] for c in range(ci, ce)]).astype(np.int32)
            ys = np.stack([val_tokens[c * T + 1 : (c + 1) * T + 1] for c in range(ci, ce)]).astype(np.int32)
            xb_j, valid_b = _place_eval_batch(xs)
            yb_j, _ = _place_eval_batch(ys)
            tok_nll = np.asarray(_gather_pytree_to_host(_quarter_token_nll(params, xb_j, yb_j)))[:valid_b]
            for qi in range(4):
                s0 = qi * q_len
                s1 = T if qi == 3 else (qi + 1) * q_len
                sl = tok_nll[:, s0:s1]
                q_sums[qi] += float(np.sum(sl))
                q_cnts[qi] += int(sl.size)
        h_metrics["quarter_nll_nats"] = [round(float(q_sums[i] / max(1, q_cnts[i])), 4) for i in range(4)]
        results["horizons"][f"T{T}"] = h_metrics

    diag_T = min(seq_lengths[0], len(val_tokens) - 2)
    if diag_T >= 16 and any(c is not None for c in spec.layer_attn_cfgs):
        host_p = _gather_pytree_to_host(params)
        xd = jnp.asarray(val_tokens[:diag_T], dtype=jnp.int32)[None, :]
        x_cur = jnp.take(host_p["tok_emb"].astype(compute_dtype), xd, axis=0)
        proj_prec = jax.lax.Precision.HIGHEST if compute_dtype == jnp.float32 else jax.lax.Precision.DEFAULT
        for li in range(spec.n_layers):
            bp = host_p["blocks"][li]
            h1 = _jax_rmsnorm(x_cur, bp["norm1"])
            acfg = spec.layer_attn_cfgs[li]
            if acfg is None:
                a_out = _jax_standard_gqa_rope_forward(spec, bp["attn"], h1, mesh=None)
            else:
                a_out_cfg = JaxHelicalGQAConfig(**{**acfg.__dict__, "use_pallas_splash": False})
                a_out, diag = jax_helical_gqa_forward(a_out_cfg, bp["attn"], h1, return_diagnostics=True, mesh=None)
                if diag is not None:
                    g_np = np.asarray(diag["g"][0], dtype=np.float32)  # (H_kv, T)
                    eps_np = np.asarray(diag["eps"], dtype=np.float32)
                    dd = 1 if g_np.shape[1] > 1 else 0
                    results["clock_hierarchy"].append(
                        {
                            "layer": li,
                            "group_mean_g": [round(float(np.mean(g_np[hk])), 4) for hk in range(g_np.shape[0])],
                            "group_std_g": [round(float(np.std(g_np[hk], ddof=dd)), 4) for hk in range(g_np.shape[0])],
                            "eps": [round(float(e), 4) for e in eps_np.tolist()],
                        }
                    )
            x_cur = x_cur + a_out
            h2 = _jax_rmsnorm(x_cur, bp["norm2"])
            gu = jnp.matmul(h2, bp["w_gate_up"].astype(x_cur.dtype), precision=proj_prec)
            gp, up = jnp.split(gu, 2, axis=-1)
            x_cur = x_cur + jnp.matmul(jax.nn.silu(gp) * up, bp["w_down"].astype(x_cur.dtype), precision=proj_prec)

    return results


# ---------------------------------------------------------------------------
# 5. End-to-End TPU / JAX FSDP Pretraining & `RULER` Evaluation Loop
# ---------------------------------------------------------------------------


def run_jax_training(
    preset: TrainRunPreset,
    arm: str,
    train_tokens: Path | np.ndarray,
    val_prose_tokens: Path | np.ndarray,
    val_code_tokens: Optional[Path | np.ndarray],
    out_dir: Path,
    seed: int = 0,
    use_bf16: Optional[bool] = None,
    remat_blocks: bool = False,
    scan_backend: str = "chunked_mxu",
    fsdp_axis_size: Optional[int] = None,
    eval_interval: int = 250,
    ckpt_interval: int = 500,
    eval_ruler: bool = False,
    allow_token_wrap: bool = False,
) -> Dict[str, Any]:
    maybe_initialize_jax_distributed()
    is_lead_host = jax.process_index() == 0

    train_ds = SequentialShardedTokenDataset(train_tokens, seq_len=preset.seq_len)
    if not allow_token_wrap and preset.name != "mini_smoke":
        min_required = preset.total_tokens + preset.seq_len + 1
        if len(train_ds.tokens) < min_required:
            raise ValueError(
                f"Zero-repetition violation for preset={preset.name!r}: train shard has {len(train_ds.tokens):,} tokens, "
                f"but {min_required:,} non-overlapping tokens are required."
            )
    val_prose_ds = SequentialShardedTokenDataset(val_prose_tokens, seq_len=preset.seq_len)
    val_code_ds = SequentialShardedTokenDataset(val_code_tokens, seq_len=preset.seq_len) if val_code_tokens is not None else None

    eff_bf16 = (jax.default_backend() == "tpu") if use_bf16 is None else bool(use_bf16)
    compute_dtype = jnp.bfloat16 if eff_bf16 else jnp.float32

    spec = build_jax_transformer_spec(preset.model_cfg, arm, scan_backend=scan_backend)
    params = init_jax_transformer_params(spec, seed=seed)
    opt_state = init_adamw_state(params)
    wd_mask = build_weight_decay_mask(params)

    if is_lead_host:
        out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_base = out_dir / f"{arm}_{preset.name}_jax_latest"
    params, opt_state, start_step, tokens_seen = load_jax_checkpoint_if_exists(ckpt_base, params, opt_state)

    mesh = create_tpu_fsdp_mesh(fsdp_axis_size=fsdp_axis_size)
    data_shards = int(mesh.shape["data"])
    rep_sharding = NamedSharding(mesh, P())
    batch_sharding = NamedSharding(mesh, P("data", None)) if data_shards > 1 else None
    step_batch_sharding = NamedSharding(mesh, P(None, "data", None)) if data_shards > 1 else None

    params = shard_pytree_for_tpu_fsdp(params, mesh)
    opt_state = {
        "count": _place_global_array(opt_state["count"], rep_sharding),
        "m": shard_pytree_for_tpu_fsdp(opt_state["m"], mesh),
        "v": shard_pytree_for_tpu_fsdp(opt_state["v"], mesh),
    }
    param_shardings = jax.tree_util.tree_map(lambda a: a.sharding, params)
    opt_shardings = jax.tree_util.tree_map(lambda a: a.sharding, opt_state)

    # Scale per-device microbatch across data-parallel TPU slices when divisible (`4 * 8 = 32` at 350M, `2 * 8 = 16` at 1.2B)
    scaled_micro = preset.micro_batch_seqs * data_shards
    if data_shards > 1 and (preset.global_batch_seqs % scaled_micro == 0):
        global_micro_seqs = scaled_micro
    elif data_shards > 1 and (preset.global_batch_seqs % data_shards == 0):
        global_micro_seqs = data_shards
    else:
        assert preset.global_batch_seqs % preset.micro_batch_seqs == 0
        global_micro_seqs = preset.micro_batch_seqs

    grad_accum = preset.global_batch_seqs // global_micro_seqs
    tokens_per_step = preset.global_batch_seqs * preset.seq_len
    total_steps = max(1, math.ceil(preset.total_tokens / float(tokens_per_step)))

    def _train_step_impl(
        p: Dict[str, Any],
        ost: Dict[str, Any],
        xs_all: jax.Array,
        ys_all: jax.Array,
        lr_val: jax.Array,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], jax.Array, jax.Array]:
        def _loss_fn(pp: Dict[str, Any], xb: jax.Array, yb: jax.Array) -> jax.Array:
            _, loss = jax_transformer_forward(
                spec, pp, xb, targets=yb, compute_dtype=compute_dtype, remat_blocks=remat_blocks, mesh=mesh
            )
            assert loss is not None
            return loss

        vg_fn = jax.value_and_grad(_loss_fn)
        if grad_accum == 1:
            l0, g0 = vg_fn(p, xs_all[0], ys_all[0])
            mean_loss = l0.astype(jnp.float32)
            mean_grads = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32), g0)
        else:
            zero_grads = jax.tree_util.tree_map(lambda leaf: jnp.zeros_like(leaf, dtype=jnp.float32), p)

            def _accum_body(
                carry: Tuple[jax.Array, Dict[str, Any]],
                xy: Tuple[jax.Array, jax.Array],
            ) -> Tuple[Tuple[jax.Array, Dict[str, Any]], None]:
                loss_acc, grad_acc = carry
                xb, yb = xy
                l_mb, g_mb = vg_fn(p, xb, yb)
                new_loss = loss_acc + l_mb.astype(jnp.float32)
                new_grad = jax.tree_util.tree_map(lambda a, b: a + b.astype(jnp.float32), grad_acc, g_mb)
                return (new_loss, new_grad), None

            (loss_sum, grad_sum), _ = jax.lax.scan(
                _accum_body,
                (jnp.array(0.0, dtype=jnp.float32), zero_grads),
                (xs_all, ys_all),
            )
            inv_acc = 1.0 / float(grad_accum)
            mean_loss = loss_sum * inv_acc
            mean_grads = jax.tree_util.tree_map(lambda g: g * inv_acc, grad_sum)

        new_p, new_ost, g_norm = adamw_step(
            p,
            ost,
            mean_grads,
            wd_mask=wd_mask,
            lr=lr_val,
            weight_decay=preset.weight_decay,
            grad_clip=preset.grad_clip,
        )
        return new_p, new_ost, mean_loss, g_norm

    _train_step = jax.jit(
        _train_step_impl,
        out_shardings=(param_shardings, opt_shardings, rep_sharding, rep_sharding),
    )

    @jax.jit
    def _eval_loss(p: Dict[str, Any], xb: jax.Array, yb: jax.Array) -> jax.Array:
        _, loss = jax_transformer_forward(
            spec, p, xb, targets=yb, compute_dtype=compute_dtype, remat_blocks=False, mesh=mesh
        )
        assert loss is not None
        return loss

    def _place_batch(arr_np: np.ndarray) -> jax.Array:
        j_np = arr_np.astype(np.int32)
        if batch_sharding is not None and j_np.shape[0] % data_shards == 0:
            return _place_global_array(j_np, batch_sharding)
        return jnp.asarray(j_np, dtype=jnp.int32)

    def _place_step_batches(arr_3d: np.ndarray) -> jax.Array:
        j_np = arr_3d.astype(np.int32)
        if step_batch_sharding is not None and j_np.shape[1] % data_shards == 0:
            return _place_global_array(j_np, step_batch_sharding)
        return jnp.asarray(j_np, dtype=jnp.int32)

    def _eval_split(ds: SequentialShardedTokenDataset, max_batches: int = 8) -> float:
        losses: List[float] = []
        for bi in range(max_batches):
            xs, ys = ds.fetch_microbatch_numpy(bi, global_micro_seqs, 0, 1, 0, global_micro_seqs)
            l_v = _eval_loss(params, _place_batch(xs), _place_batch(ys))
            losses.append(float(_gather_pytree_to_host(l_v)))
        return float(sum(losses) / max(1, len(losses)))

    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for step in range(start_step, total_steps):
        lr = cosine_lr_step(step, total_steps, preset.warmup_steps, preset.peak_lr, preset.min_lr)
        xs_list: List[np.ndarray] = []
        ys_list: List[np.ndarray] = []
        for acc_i in range(grad_accum):
            xs, ys = train_ds.fetch_microbatch_numpy(
                global_step=step,
                global_batch_seqs=preset.global_batch_seqs,
                rank=0,
                world_size=1,
                accum_idx=acc_i,
                micro_batch_seqs=global_micro_seqs,
            )
            xs_list.append(xs)
            ys_list.append(ys)

        xs_step = _place_step_batches(np.stack(xs_list, axis=0))
        ys_step = _place_step_batches(np.stack(ys_list, axis=0))
        lr_arr = _place_global_array(np.asarray(lr, dtype=np.float32), rep_sharding)
        params, opt_state, step_loss_arr, g_norm_arr = _train_step(params, opt_state, xs_step, ys_step, lr_arr)
        tokens_seen = (step + 1) * tokens_per_step

        if ((step + 1) % eval_interval == 0) or (step + 1 == total_steps):
            step_loss = float(_gather_pytree_to_host(step_loss_arr))
            g_norm_f = float(_gather_pytree_to_host(g_norm_arr))
            is_final_step = (step + 1) == total_steps
            toks_per_eval = max(1, global_micro_seqs * preset.seq_len)
            if is_final_step and preset.name != "mini_smoke":
                prose_batches = max(1, (len(val_prose_ds.tokens) - 1) // toks_per_eval)
                code_batches = (
                    max(1, (len(val_code_ds.tokens) - 1) // toks_per_eval) if val_code_ds is not None else 0
                )
            else:
                prose_batches = 8
                code_batches = 8

            val_prose = _eval_split(val_prose_ds, max_batches=prose_batches)
            val_code = _eval_split(val_code_ds, max_batches=code_batches) if val_code_ds is not None else val_prose
            comb = 0.85 * val_prose + 0.15 * val_code
            dt = max(1e-6, time.perf_counter() - t0)
            tok_s = ((step + 1 - start_step) * tokens_per_step) / dt
            rec = {
                "step": step + 1,
                "tokens_seen": tokens_seen,
                "train_loss": round(step_loss, 4),
                "val_prose_nll": round(val_prose, 4),
                "val_code_nll": round(val_code, 4),
                "val_combined_nll": round(comb, 4),
                "val_full_shard": bool(is_final_step and preset.name != "mini_smoke"),
                "grad_norm": round(g_norm_f, 4),
                "lr": round(lr, 7),
                "tok_per_sec": round(tok_s, 1),
            }
            history.append(rec)
            if is_lead_host:
                print(
                    f"[JAX/{jax.default_backend()} {arm} step {step+1}/{total_steps}] "
                    f"tok={tokens_seen:,} train={rec['train_loss']:.4f} comb={comb:.4f} ({tok_s:,.0f} tok/s)",
                    flush=True,
                )

        if ((step + 1) % ckpt_interval == 0) or (step + 1 == total_steps):
            save_atomic_jax_checkpoint(ckpt_base, spec, preset, params, opt_state, step + 1, tokens_seen)

    pt_ckpt_path = out_dir / f"{arm}_{preset.name}_exported_pt.pt"
    export_jax_params_to_pytorch_checkpoint(pt_ckpt_path, spec, preset, params, total_steps, tokens_seen)

    if history:
        last_rec = history[-1]
        final_val_fields = {
            "final_val_prose_nll": last_rec["val_prose_nll"],
            "final_val_code_nll": last_rec["val_code_nll"],
            "final_val_combined_nll": last_rec["val_combined_nll"],
        }
    else:
        final_val_fields = {}

    summary: Dict[str, Any] = {
        "backend": jax.default_backend(),
        "device_count": jax.device_count(),
        "process_count": jax.process_count(),
        "mesh_shape": dict(mesh.shape),
        "global_micro_batch_seqs": global_micro_seqs,
        "grad_accum": grad_accum,
        "preset": preset.name,
        "arm": arm,
        "params": count_jax_parameters(params),
        "total_steps": total_steps,
        "tokens_seen": tokens_seen,
        **final_val_fields,
        "history": history,
        "exported_pytorch_checkpoint": str(pt_ckpt_path),
    }

    if eval_ruler:
        is_smoke = preset.name == "mini_smoke"
        horizons = (64, 128) if is_smoke else (4096, 16384, 32768, 65536)
        summary["zero_shot_ruler"] = evaluate_jax_gqa_ruler_and_clocks(
            spec=spec,
            params=params,
            val_tokens=val_prose_ds.tokens,
            seq_lengths=horizons,
            n_eval=4 if is_smoke else 64,
            batch_size=2 if is_smoke else max(4, data_shards),
            compute_dtype=compute_dtype,
            mesh=mesh,
        )

    if is_lead_host:
        (out_dir / f"{arm}_{preset.name}_jax_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="JAX/TPU v5e-64 & v4-64 350M/1.2B GQA Scaling Runner")
    parser.add_argument("--preset", default="stage1_350m", choices=["mini_smoke", "stage1_350m", "stage1_350m_isoflop_6p2b", "stage2_1p3b"])
    parser.add_argument("--arm", default="helical_gqa_v21", choices=list(VALID_GQA_ARMS))
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory with train_mixed.bin (or train.bin), val_prose.bin, val_code.bin",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bf16", action="store_true", help="Force bf16 activations (default on TPU)")
    parser.add_argument("--fp32", action="store_true", help="Force fp32 activations")
    parser.add_argument("--remat", action="store_true", help="Enable per-block activation checkpointing (jax.checkpoint)")
    parser.add_argument("--scan-backend", default="chunked_mxu", choices=["chunked_mxu", "associative"])
    parser.add_argument("--fsdp-axis-size", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--ckpt-interval", type=int, default=500)
    parser.add_argument("--eval-ruler", action="store_true")
    parser.add_argument("--allow-token-wrap", action="store_true")
    args = parser.parse_args()

    preset = get_preset(args.preset, total_tokens_override=args.total_tokens)
    use_bf16: Optional[bool] = False if args.fp32 else (True if args.bf16 else None)
    code_bin = args.data_dir / "val_code.bin"

    train_bin = resolve_train_shard_path(args.data_dir)
    run_jax_training(
        preset=preset,
        arm=args.arm,
        train_tokens=train_bin,
        val_prose_tokens=args.data_dir / "val_prose.bin",
        val_code_tokens=code_bin if code_bin.exists() else None,
        out_dir=args.out_dir,
        seed=args.seed,
        use_bf16=use_bf16,
        remat_blocks=args.remat,
        scan_backend=args.scan_backend,
        fsdp_axis_size=args.fsdp_axis_size,
        eval_interval=args.eval_interval,
        ckpt_interval=args.ckpt_interval,
        eval_ruler=args.eval_ruler,
        allow_token_wrap=args.allow_token_wrap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
