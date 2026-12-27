"""Drop-In Pretrained Bias-Free GQA (`d_head = 128`: Llama-3 / Mistral / Gemma) Retrofit Helper for `HelicalStateGatedGQA`.

Provides:
1. `calibrate_sigma_logit_planes`: exact causal across-key attention-logit standard deviation
   `sigma_logit(l, h, j) = sqrt(E_m[Var_{n <= m}(ell_{m,n}^{(j)})])` (invariant to key-independent softmax shifts)
   to identify the `2` least-impact rotary planes to evict for `124+4` Dekker slot carving (`+0.0034` nats step-0
   shock on `OLMo-2-0425-1B`, `10.9x` cleaner than blind `[:-2]` and `1,074x` cleaner than DroPE; Appendix D).
2. `retrofit_qkv_weights_into_helical_gqa`: maps pretrained bias-free `(q_proj, k_proj, v_proj, o_proj)` matrices
   into a single fused `HelicalStateGatedGQA` block (`helical_gqa_v21` or `split_ema2_linear_gqa`), supporting both
   default `[62, 63]` eviction and calibrated `evict_planes` (`(2,)` uniform or `(n_kv_heads, 2)` per-KV-group),
   HuggingFace `'half_split'` `(j, j + 64)` and `'interleaved'` `(2j, 2j + 1)` layouts, lossless `V`/`O` copy, and
   optional opt-in Jacobian measure (`enable_jacobian=True`).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch

from state_gated_rope.gqa_v21 import HelicalStateGatedGQA, Q_SCALE_124_TO_128


@torch.no_grad()
def calibrate_sigma_logit_planes(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    n_evict: int = 2,
    rope_layout: str = "half_split",
    per_kv_group: bool = True,
    is_causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rank all 64 rotary planes by causal across-key attention-logit std `sigma_logit` and return the lowest `n_evict`.

    Args:
        q_rot: Rotated calibration queries `(B, H_q, T, 128)`.
        k_rot: Rotated calibration keys `(B, H_kv, T, 128)`.
        n_evict: Number of rotary planes to evict (default `2` -> `4` Dekker channels).
        rope_layout: `'half_split'` (`(j, j+64)`, HuggingFace default) or `'interleaved'` (`(2j, 2j+1)`).
        per_kv_group: If `True`, returns `(H_kv, n_evict)` per-KV-group plane indices; if `False`, returns
            shared `(n_evict,)` plane indices averaged across all KV groups (directly usable with shared `inv_freq`).
        is_causal: Evaluate strictly causal `n <= m` across-key variance (skipping degenerate `m = 0`).

    Returns:
        `(evict_planes, sigma_logit)` where `sigma_logit` has shape `(H_kv, 64)` (or `(64,)` when `per_kv_group=False`).
    """
    if q_rot.ndim != 4 or k_rot.ndim != 4 or q_rot.shape[-1] != 128 or k_rot.shape[-1] != 128:
        raise ValueError(f"Expected (B, H, T, 128) tensors, got q={tuple(q_rot.shape)}, k={tuple(k_rot.shape)}")
    if q_rot.shape[0] != k_rot.shape[0] or q_rot.shape[2] != k_rot.shape[2]:
        raise ValueError(
            f"Batch and sequence dimensions must match between q_rot and k_rot, got q={tuple(q_rot.shape)}, k={tuple(k_rot.shape)}"
        )
    B, Hq, T, _ = q_rot.shape
    Hk = k_rot.shape[1]
    if Hq % Hk != 0:
        raise ValueError(f"H_q={Hq} must be divisible by H_kv={Hk}")
    if not (1 <= n_evict < 64):
        raise ValueError(f"n_evict must be in [1, 63], got {n_evict}")
    if T < 2:
        raise ValueError(f"Calibration requires T >= 2 for across-key variance, got T={T}")
    G = Hq // Hk

    qf = q_rot.float()
    kf = k_rot.float()
    if rope_layout == "half_split":
        qe, qo = qf[..., :64], qf[..., 64:]
        ke, ko = kf[..., :64], kf[..., 64:]
    elif rope_layout == "interleaved":
        qe, qo = qf[..., 0::2], qf[..., 1::2]
        ke, ko = kf[..., 0::2], kf[..., 1::2]
    else:
        raise ValueError(f"rope_layout must be 'half_split' or 'interleaved', got {rope_layout!r}")

    ke_rep = ke.repeat_interleave(G, dim=1)
    ko_rep = ko.repeat_interleave(G, dim=1)
    inv_sqrt_d = 1.0 / math.sqrt(128.0)

    # Exact across-key variance of per-plane logit contribution ell_{m,n}^{(j)} for each query m
    # (invariant to key-independent softmax shifts c_m)
    var_acc = torch.zeros((Hq, 64), device=qf.device, dtype=torch.float64)
    start_m = 1 if is_causal else 0
    for m in range(start_m, T):
        k_end = (m + 1) if is_causal else T
        # (B, Hq, 1, 64) * (B, Hq, k_end, 64) -> (B, Hq, k_end, 64)
        ell = (qe[:, :, m : m + 1, :] * ke_rep[:, :, :k_end, :] + qo[:, :, m : m + 1, :] * ko_rep[:, :, :k_end, :]) * inv_sqrt_d
        var_m = ell.double().var(dim=2, unbiased=False)  # (B, Hq, 64)
        var_acc += var_m.mean(dim=0)
    var_mean = var_acc / float(T - start_m)
    # Pool variance across G query heads sharing each KV group
    var_kv = var_mean.view(Hk, G, 64).mean(dim=1)  # (Hk, 64)
    if per_kv_group:
        sigma = torch.sqrt(var_kv.clamp(min=0.0)).float()
        evict = torch.argsort(sigma, dim=-1)[:, :n_evict]
        evict, _ = torch.sort(evict, dim=-1)
        return evict, sigma
    sigma_shared = torch.sqrt(var_kv.mean(dim=0).clamp(min=0.0)).float()
    evict_shared = torch.sort(torch.argsort(sigma_shared)[:n_evict]).values
    return evict_shared, sigma_shared


def _resolve_kept_planes(
    evict_planes: Optional[Sequence[int] | torch.Tensor],
    n_kv_heads: int,
) -> Tuple[torch.Tensor, bool]:
    """Return `(kept_planes: (H_kv, 62) LongTensor, is_uniform: bool)`."""
    if evict_planes is None:
        kept_1d = torch.arange(62, dtype=torch.long)
        return kept_1d.unsqueeze(0).expand(n_kv_heads, 62).contiguous(), True
    ev_raw = evict_planes if isinstance(evict_planes, torch.Tensor) else torch.as_tensor(evict_planes)
    if ev_raw.dtype == torch.bool or ev_raw.is_floating_point() or ev_raw.is_complex():
        raise ValueError(f"evict_planes must contain integer indices, got dtype {ev_raw.dtype}")
    ev_t = ev_raw.to(dtype=torch.long)
    if ev_t.ndim == 1:
        if ev_t.numel() != 2 or int(ev_t[0]) == int(ev_t[1]) or not ((ev_t >= 0).all() and (ev_t < 64).all()):
            raise ValueError(f"Uniform evict_planes must contain 2 distinct indices in [0, 63], got {ev_t.tolist()}")
        ev_set = set(ev_t.tolist())
        kept_1d = torch.tensor([j for j in range(64) if j not in ev_set], dtype=torch.long)
        return kept_1d.unsqueeze(0).expand(n_kv_heads, 62).contiguous(), True
    if ev_t.ndim == 2 and ev_t.shape == (n_kv_heads, 2):
        rows = []
        for hk in range(n_kv_heads):
            e0, e1 = int(ev_t[hk, 0]), int(ev_t[hk, 1])
            if e0 == e1 or not (0 <= e0 < 64 and 0 <= e1 < 64):
                raise ValueError(f"Invalid evict_planes row {hk}: {(e0, e1)}")
            rows.append([j for j in range(64) if j not in (e0, e1)])
        kept = torch.tensor(rows, dtype=torch.long)
        is_uniform = bool((kept == kept[0:1]).all().item())
        return kept, is_uniform
    raise ValueError(f"evict_planes must have shape (2,) or ({n_kv_heads}, 2), got {tuple(ev_t.shape)}")


def _extract_kept62_interleaved_qk(
    weight: torch.Tensor,
    n_heads: int,
    kept_planes_per_head: torch.Tensor,
    rope_layout: str,
) -> torch.Tensor:
    """Convert `(n_heads * 128, d_model)` Q/K weights to interleaved `(n_heads * 124, d_model)` over `kept_planes`."""
    d_model = weight.shape[1]
    w_h = weight.view(n_heads, 128, d_model)
    kept = kept_planes_per_head.to(device=weight.device)
    if rope_layout == "half_split":
        even_all = w_h[:, :64, :]
        odd_all = w_h[:, 64:128, :]
    elif rope_layout == "interleaved":
        even_all = w_h[:, 0::2, :]
        odd_all = w_h[:, 1::2, :]
    else:
        raise ValueError(f"rope_layout must be 'half_split' or 'interleaved', got {rope_layout!r}")
    idx = kept.unsqueeze(-1).expand(n_heads, 62, d_model)
    even_ch = torch.gather(even_all, dim=1, index=idx)
    odd_ch = torch.gather(odd_all, dim=1, index=idx)
    return torch.stack([even_ch, odd_ch], dim=2).reshape(n_heads * 124, d_model)


@torch.no_grad()
def retrofit_qkv_weights_into_helical_gqa(
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    o_weight: torch.Tensor,
    d_gate: int = 32,
    rope_base: float = 500_000.0,
    clock_mode: str = "ema",
    n_zero_floor_groups: Optional[int] = None,
    init_u_std: float = 0.01,
    seed: int = 0,
    rope_layout: str = "half_split",
    evict_planes: Optional[Sequence[int] | torch.Tensor] = None,
    enable_jacobian: bool = False,
    jacobian_eps: float = 1e-4,
    jacobian_beta: float = 1.0,
    jacobian_ruler_zero: bool = True,
) -> HelicalStateGatedGQA:
    """Construct a `HelicalStateGatedGQA` module warm-started from `(q_weight, k_weight, v_weight, o_weight)`.

    Expected standard Linear weight shapes (`(out_features, in_features)`):
      - `q_weight`: `(n_heads * 128, d_model)`
      - `k_weight`: `(n_kv_heads * 128, d_model)`
      - `v_weight`: `(n_kv_heads * 128, d_model)`
      - `o_weight`: `(d_model, n_heads * 128)`
      - `rope_layout`: `'half_split'` (HuggingFace Llama-3 / Qwen-2.5 default) or `'interleaved'` (`StandardRoPEGQA`).
      - `evict_planes`: optional `(2,)` uniform or `(n_kv_heads, 2)` per-KV-group indices from
        `calibrate_sigma_logit_planes`. Updates `helical.inv_freq` persistently (`(64,)` when uniform, native
        `(n_kv_heads, 64)` when heterogeneous per KV group) so every KV group rotates its 62 surviving Q/K planes
        at their exact pretrained frequencies (slots `62..63` hold the 2 evicted frequencies for V channels `124..127`),
        protected as `fp32` across `.bfloat16()` casts and `state_dict()` save/reload; also stores `kept_planes`.
    """
    q_out, d_model = q_weight.shape
    k_out, d_k_in = k_weight.shape
    v_out, d_v_in = v_weight.shape
    if q_out % 128 != 0 or k_out % 128 != 0 or v_out != k_out:
        raise ValueError(
            f"Expected d_head=128 GQA projections, got q={tuple(q_weight.shape)}, "
            f"k={tuple(k_weight.shape)}, v={tuple(v_weight.shape)}"
        )
    if d_k_in != d_model or d_v_in != d_model or o_weight.shape != (d_model, q_out):
        raise ValueError("Mismatched d_model dimensions across (q, k, v, o) weight matrices.")

    n_heads = q_out // 128
    n_kv_heads = k_out // 128
    group_size = n_heads // n_kv_heads
    dev = q_weight.device
    dt = q_weight.dtype

    helical = HelicalStateGatedGQA(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_gate=d_gate,
        rope_base=rope_base,
        n_zero_floor_groups=n_zero_floor_groups,
        clock_mode=clock_mode,
        enable_jacobian=enable_jacobian,
        jacobian_eps=jacobian_eps,
        jacobian_beta=jacobian_beta,
        jacobian_ruler_zero=jacobian_ruler_zero,
    ).to(device=dev, dtype=dt)

    kept_kv, is_uniform = _resolve_kept_planes(evict_planes, n_kv_heads)
    kept_q = kept_kv.repeat_interleave(group_size, dim=0)

    full_inv_freq = helical.inv_freq.detach().float().clone()
    helical.register_buffer("kept_planes", kept_kv.to(device=dev), persistent=False)
    if evict_planes is not None:
        # Build exact per-KV-group frequency table: slots 0..61 hold each group's 62 surviving Q/K frequencies,
        # while slots 62..63 hold the 2 evicted frequencies used only by Value channels 124..127.
        freq_rows = []
        for hk in range(n_kv_heads):
            kept_row = kept_kv[hk].tolist()
            ev_row = sorted(set(range(64)) - set(kept_row))
            freq_rows.append(torch.cat([full_inv_freq[kept_row], full_inv_freq[ev_row]], dim=0))
        new_freq_kv = torch.stack(freq_rows, dim=0)  # (n_kv_heads, 64)
        helical.set_per_group_inv_freq(new_freq_kv[0] if is_uniform else new_freq_kv)

    # Extract surviving 62 rotary planes (124 channels) in interleaved (2j, 2j+1) order; undo Q_SCALE_124_TO_128 on Q
    # so initial pre-adaptation Q·K / sqrt(128) logits preserve exact pretrained magnitude on all surviving planes.
    inv_q_scale = 1.0 / Q_SCALE_124_TO_128
    q_124 = (_extract_kept62_interleaved_qk(q_weight, n_heads, kept_q, rope_layout).float() * inv_q_scale).to(dt)
    k_124 = _extract_kept62_interleaved_qk(k_weight, n_kv_heads, kept_kv, rope_layout)
    v_128 = v_weight.reshape(128 * n_kv_heads, d_model)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    u_rows = (torch.randn((helical.u_dim, d_model), generator=gen, dtype=torch.float32) * init_u_std).to(device=dev, dtype=dt)

    fused_qkvu = torch.cat([q_124, k_124, v_128, u_rows], dim=0)
    assert fused_qkvu.shape == helical.qkvu.weight.shape
    helical.qkvu.weight.copy_(fused_qkvu)
    helical.o_proj.weight.copy_(o_weight)

    # Gentle warm-start helical decay so long-range attention starts nearly unattenuated at step 0
    if helical.spiral_eta is not None:
        init_lams = (
            torch.logspace(math.log10(1e-4), math.log10(1e-2), steps=n_kv_heads, dtype=torch.float32)
            if n_kv_heads > 1
            else torch.tensor([1e-3], dtype=torch.float32)
        )
        helical.spiral_eta.copy_(torch.log(torch.expm1(init_lams)).to(device=dev, dtype=helical.spiral_eta.dtype))

    return helical
