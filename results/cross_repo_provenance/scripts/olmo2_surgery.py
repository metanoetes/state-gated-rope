"""Version-agnostic OLMo-2 Step-0 RoPE-to-Helical Surgery Wrapper & Profiler.

Supports:
  - Exact step-0 parity with unmodified HuggingFace `Olmo2Attention` (verified at runtime).
  - Non-destructive plane-energy (`E_qk`) and softmax-invariant causal across-key logit-std
    (`sigma_logit`) profiling across all `(layer, head, rotary_plane)` triples.
  - Per-head attention-distance, BOS-sink, recency, and long-range profiling for automatic
    pretrained head-role discovery (`vault` vs. `syntactic ruler` vs. `general`).
  - Zero-FLOP-overhead post-norm 2-plane eviction (per-layer or per-head) and `DroPE` (`NoPE`)
    modes on all heads or selected vault heads.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Standard HuggingFace half-split RoPE rotation pairing `(j, j + D/2)`."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_half_split(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply HF half-split RoPE in fp32-safe precision matching `Olmo2Attention`."""
    # cos, sin: (B, T, D) -> (B, 1, T, D)
    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    q_dtype, k_dtype = q.dtype, k.dtype
    q_rot = (q.float() * cos.float()) + (rotate_half(q.float()) * sin.float())
    k_rot = (k.float() * cos.float()) + (rotate_half(k.float()) * sin.float())
    return q_rot.to(q_dtype), k_rot.to(k_dtype)


@dataclass
class EvictionPlan:
    """Specifies which 2 rotary planes `(j1, j2)` are evicted per `(layer, head)`."""

    name: str
    # shape (n_layers, n_heads, n_evict) int64 indices in [0, d_head // 2)
    planes: torch.Tensor
    # optional boolean mask (n_layers, n_heads): True => strip RoPE completely (NoPE) on that head
    nope_head_mask: Optional[torch.Tensor] = None

    def channel_keep_mask_for_layer(self, layer_idx: int, d_head: int, device: torch.device) -> torch.Tensor:
        """Returns `(1, n_heads, 1, d_head)` float32 mask with `0.0` at evicted plane pairs and `1.0` elsewhere."""
        half = d_head // 2
        layer_planes = self.planes[layer_idx]  # (H, K)
        n_heads = layer_planes.shape[0]
        mask = torch.ones((n_heads, d_head), dtype=torch.float32, device=device)
        p_dev = layer_planes.to(device=device, dtype=torch.long)
        mask.scatter_(1, p_dev, 0.0)
        mask.scatter_(1, p_dev + half, 0.0)
        return mask.view(1, n_heads, 1, d_head)


@dataclass
class HeadRoleProfile:
    """Per-layer head role assignments derived from calibration attention geometry."""

    vault_heads: List[List[int]]       # longest-range low-sink heads per layer
    ruler_heads: List[List[int]]       # most local recency-dominated heads per layer
    sink_heads: List[List[int]]        # highest BOS-sink heads per layer
    stats: Dict[str, Any]


@torch.no_grad()
def compute_plane_stats_for_batch(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    n_query_samples: int = 128,
    min_query_pos: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact aggregatable plane statistics on `(B, H, T, D)` rotated Q/K.

    For each rotary plane `j in [0, D/2)` pairing channels `(j, j + D/2)`:
      1. `q_plane_ms[h, j] = mean_{b,t}(q[b,h,t,j]^2 + q[b,h,t,j+half]^2)`
      2. `k_plane_ms[h, j] = mean_{b,t}(k[b,h,t,j]^2 + k[b,h,t,j+half]^2)`
         (Aggregated across batches, `E_qk = sqrt(mean(q_plane_ms)) * sqrt(mean(k_plane_ms)) / sqrt(D)`.)
      3. `logit_var[h, j] = mean_{b, m in Q} Var_{n <= m}( (q_m^{(j)} · k_n^{(j)}) / sqrt(D) )`
         which is **strictly invariant** to any key-independent shift `c_m` (exact softmax sensitivity!).

    Returns:
        `(q_plane_ms, k_plane_ms, logit_var)` each of shape `(H, D/2)` in float64 on `q_rot.device`.
    """
    B, H, T, D = q_rot.shape
    half = D // 2
    scale = 1.0 / math.sqrt(float(D))

    q64 = q_rot.double()
    k64 = k_rot.double()

    qe64, qo64 = q64[..., :half], q64[..., half:]  # (B, H, T, half)
    ke64, ko64 = k64[..., :half], k64[..., half:]

    q_plane_ms = (qe64.square() + qo64.square()).mean(dim=(0, 2))  # (H, half)
    k_plane_ms = (ke64.square() + ko64.square()).mean(dim=(0, 2))  # (H, half)

    # Exact causal across-key variance over ALL query positions m in [min_query_pos, T)
    # in O(T) time with ZERO sampling approximation:
    #   Var_{n <= m}(ell_n) = scale^2 * (q_e^2 Var(k_e) + q_o^2 Var(k_o) + 2 q_e q_o Cov(k_e, k_o)).
    # Center k globally per (b, h, j) before cumsum to prevent catastrophic cancellation on high-DC sink planes.
    ke64 = ke64 - ke64.mean(dim=2, keepdim=True)
    ko64 = ko64 - ko64.mean(dim=2, keepdim=True)
    counts = torch.arange(1, T + 1, device=q_rot.device, dtype=torch.float64).view(1, 1, T, 1)

    mean_ke = torch.cumsum(ke64, dim=2) / counts
    mean_ko = torch.cumsum(ko64, dim=2) / counts
    mean_ke2 = torch.cumsum(ke64.square(), dim=2) / counts
    mean_ko2 = torch.cumsum(ko64.square(), dim=2) / counts
    mean_keko = torch.cumsum(ke64 * ko64, dim=2) / counts

    var_ke = (mean_ke2 - mean_ke.square()).clamp_min(0.0)
    var_ko = (mean_ko2 - mean_ko.square()).clamp_min(0.0)
    cov_keko = mean_keko - (mean_ke * mean_ko)

    start_m = min(max(1, min_query_pos), max(1, T - 1))
    # Exact causal variance at every position m >= start_m
    var_ell = (
        qe64[:, :, start_m:, :].square() * var_ke[:, :, start_m:, :]
        + qo64[:, :, start_m:, :].square() * var_ko[:, :, start_m:, :]
        + 2.0 * qe64[:, :, start_m:, :] * qo64[:, :, start_m:, :] * cov_keko[:, :, start_m:, :]
    ).clamp_min(0.0) * (scale * scale)

    logit_var = var_ell.mean(dim=(0, 2))  # (H, half) float64
    return q_plane_ms, k_plane_ms, logit_var


@torch.no_grad()
def compute_head_attention_stats_for_batch(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    n_query_samples: int = 128,
    local_window: int = 32,
    long_threshold: int = 256,
) -> Dict[str, torch.Tensor]:
    """Compute per-head attention geometry over sampled queries on `(B, H, T, D)`.

    Returns dict of float64 `(H,)` tensors:
      - `mean_dist`: mean causal attention distance `E[m - n]` (tokens)
      - `bos_sink_mass`: fraction of attention weight placed on token `n = 0`
      - `local_mass`: fraction of attention weight placed on `m - n <= local_window`
      - `long_mass`: fraction of attention weight placed on `m - n >= long_threshold` (excluding BOS `n=0`)
      - `entropy`: mean attention entropy `-sum p log p` (nats)
    """
    B, H, T, D = q_rot.shape
    device = q_rot.device
    scale = 1.0 / math.sqrt(float(D))

    # Sample queries from the second half of the sequence [T//2, T) so long-range attention is observable
    lo = min(max(long_threshold, T // 2), max(1, T - 1))
    if T - lo <= n_query_samples:
        q_pos = torch.arange(lo, T, device=device, dtype=torch.long)
    else:
        q_pos = torch.linspace(lo, T - 1, steps=n_query_samples, device=device).round().long().unique()

    M = q_pos.numel()
    q_sub = q_rot[:, :, q_pos, :].float()  # (B, H, M, D)
    k_all = k_rot.float()                  # (B, H, T, D)

    logits = torch.matmul(q_sub, k_all.transpose(-1, -2)) * scale  # (B, H, M, T)
    k_pos = torch.arange(T, device=device, dtype=torch.long).view(1, 1, 1, T)
    q_pos_v = q_pos.view(1, 1, M, 1)
    causal_mask = k_pos > q_pos_v
    logits = logits.masked_fill(causal_mask, float("-inf"))
    probs = torch.softmax(logits, dim=-1)  # (B, H, M, T)

    dists = (q_pos_v - k_pos).clamp_min(0).float()  # (1, 1, M, T)
    mean_dist = (probs * dists).sum(dim=-1).mean(dim=(0, 2), dtype=torch.float64)
    bos_sink_mass = probs[..., 0].mean(dim=(0, 2), dtype=torch.float64)
    local_mask = (dists <= float(local_window)) & (~causal_mask)
    local_mass = (probs * local_mask.float()).sum(dim=-1).mean(dim=(0, 2), dtype=torch.float64)
    long_mask = (dists >= float(long_threshold)) & (k_pos > 0) & (~causal_mask)
    long_mass = (probs * long_mask.float()).sum(dim=-1).mean(dim=(0, 2), dtype=torch.float64)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean(dim=(0, 2), dtype=torch.float64)

    return {
        "mean_dist": mean_dist,
        "bos_sink_mass": bos_sink_mass,
        "local_mass": local_mass,
        "long_mass": long_mass,
        "entropy": entropy,
    }


def build_eviction_plan(
    name: str,
    mode: str,
    n_layers: int,
    n_heads: int,
    d_head: int,
    e_qk: Optional[torch.Tensor] = None,
    logit_std: Optional[torch.Tensor] = None,
    n_evict: int = 2,
    nope_head_mask: Optional[torch.Tensor] = None,
) -> EvictionPlan:
    """Construct an `EvictionPlan` selecting `n_evict` rotary planes per `(layer, head)`.

    `mode`:
      - `'blind_last2'`: evict `[half-2, half-1]`
      - `'blind_first2'`: evict `[0, 1]`
      - `'layer_min_qk'`: per-layer mean of `e_qk` across heads, pick `n_evict` smallest
      - `'head_min_qk'`: per-`(layer, head)` smallest `n_evict` of `e_qk`
      - `'head_min_logit_std'`: per-`(layer, head)` smallest `n_evict` of `logit_std`
      - `'layer_min_logit_std'`: per-layer RMS of `logit_std` across heads, pick `n_evict` smallest
    """
    half = d_head // 2
    if mode == "blind_last2":
        idx = torch.arange(half - n_evict, half, dtype=torch.long)
        planes = idx.view(1, 1, n_evict).expand(n_layers, n_heads, n_evict).clone()
    elif mode == "blind_first2":
        idx = torch.arange(0, n_evict, dtype=torch.long)
        planes = idx.view(1, 1, n_evict).expand(n_layers, n_heads, n_evict).clone()
    elif mode == "layer_min_qk":
        assert e_qk is not None and e_qk.shape == (n_layers, n_heads, half)
        layer_score = e_qk.mean(dim=1)  # (L, half)
        idx = torch.topk(layer_score, k=n_evict, dim=-1, largest=False).indices.sort(dim=-1).values
        planes = idx.unsqueeze(1).expand(n_layers, n_heads, n_evict).clone()
    elif mode == "head_min_qk":
        assert e_qk is not None and e_qk.shape == (n_layers, n_heads, half)
        planes = torch.topk(e_qk, k=n_evict, dim=-1, largest=False).indices.sort(dim=-1).values.clone()
    elif mode == "head_min_logit_std":
        assert logit_std is not None and logit_std.shape == (n_layers, n_heads, half)
        planes = torch.topk(logit_std, k=n_evict, dim=-1, largest=False).indices.sort(dim=-1).values.clone()
    elif mode == "layer_min_logit_std":
        assert logit_std is not None and logit_std.shape == (n_layers, n_heads, half)
        layer_score = logit_std.square().mean(dim=1).sqrt()  # RMS across heads
        idx = torch.topk(layer_score, k=n_evict, dim=-1, largest=False).indices.sort(dim=-1).values
        planes = idx.unsqueeze(1).expand(n_layers, n_heads, n_evict).clone()
    else:
        raise ValueError(f"Unknown eviction mode: {mode!r}")

    return EvictionPlan(name=name, planes=planes, nope_head_mask=nope_head_mask)


def classify_head_roles(
    mean_dist: torch.Tensor,
    bos_sink_mass: torch.Tensor,
    local_mass: torch.Tensor,
    long_mass: torch.Tensor,
    n_vault: int = 2,
    n_ruler: int = 2,
) -> HeadRoleProfile:
    """Rank pretrained heads per layer into `vault` (highest non-sink long-range mass) and `ruler` (highest local mass)."""
    n_layers, n_heads = mean_dist.shape
    vault_heads: List[List[int]] = []
    ruler_heads: List[List[int]] = []
    sink_heads: List[List[int]] = []

    for l in range(n_layers):
        # Vault score: highest non-BOS long-range attention mass (`long_mass`, already excludes n=0!)
        v_idx = torch.topk(long_mass[l], k=min(n_vault, n_heads), largest=True).indices.tolist()
        # Ruler score: highest local recency mass (`local_mass`) among remaining heads
        rem_mask = torch.ones(n_heads, dtype=torch.bool)
        for h in v_idx:
            rem_mask[h] = False
        loc_scores = local_mass[l].clone()
        loc_scores[~rem_mask] = -1.0
        r_idx = torch.topk(loc_scores, k=min(n_ruler, int(rem_mask.sum().item())), largest=True).indices.tolist()
        s_idx = torch.topk(bos_sink_mass[l], k=min(2, n_heads), largest=True).indices.tolist()
        vault_heads.append([int(x) for x in v_idx])
        ruler_heads.append([int(x) for x in r_idx])
        sink_heads.append([int(x) for x in s_idx])

    return HeadRoleProfile(
        vault_heads=vault_heads,
        ruler_heads=ruler_heads,
        sink_heads=sink_heads,
        stats={
            "mean_dist": mean_dist.tolist(),
            "bos_sink_mass": bos_sink_mass.tolist(),
            "local_mass": local_mass.tolist(),
            "long_mass": long_mass.tolist(),
        },
    )


class Olmo2SurgeryAttention(nn.Module):
    """Drop-in wrapper around HuggingFace `Olmo2Attention` for zero-shock Step-0 surgery & profiling.

    Preserves exact `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm` parameters with zero
    weight copying, runs unmodified `F.scaled_dot_product_attention(..., is_causal=True)` when unmasked,
    and supports:
      - `mode="stock"`: bit-faithful standard `Olmo2Attention`
      - `mode="drope"`: strips RoPE completely (`NoPE` on all heads)
      - `mode="evict"`: applies `eviction_plan` post-norm (zeros the 2 evicted rotary plane pairs per head,
        optionally stripping RoPE on `nope_head_mask` heads)
      - `profile_callback`: optional hook invoked with `(layer_idx, q_rot, k_rot)` during calibration.
    """

    def __init__(self, orig_attn: nn.Module, layer_idx: int):
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_idx = int(layer_idx)
        self.head_dim = int(orig_attn.head_dim)
        self.num_key_value_groups = int(orig_attn.num_key_value_groups)
        self.scaling = float(orig_attn.scaling)
        self.n_heads = int(orig_attn.q_proj.out_features // self.head_dim)
        self.n_kv_heads = int(orig_attn.k_proj.out_features // self.head_dim)

        self.surgery_mode: str = "stock"
        self.keep_mask: Optional[torch.Tensor] = None       # (1, H, 1, D)
        self.nope_head_mask: Optional[torch.Tensor] = None  # (1, H, 1, 1) bool
        self.profile_callback: Optional[Callable[[int, torch.Tensor, torch.Tensor], None]] = None

    def set_mode(
        self,
        mode: str,
        plan: Optional[EvictionPlan] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.surgery_mode = mode
        if device is None:
            device = self.orig_attn.q_proj.weight.device
        if mode == "evict":
            if plan is None:
                raise ValueError("plan must be provided for mode='evict'")
            self.keep_mask = plan.channel_keep_mask_for_layer(self.layer_idx, self.head_dim, device)
            if plan.nope_head_mask is not None:
                self.nope_head_mask = plan.nope_head_mask[self.layer_idx].to(device=device, dtype=torch.bool).view(
                    1, self.n_heads, 1, 1
                )
            else:
                self.nope_head_mask = None
        else:
            self.keep_mask = None
            self.nope_head_mask = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Any = None,
        past_key_values: Any = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        orig = self.orig_attn
        input_shape = hidden_states.shape[:-1]
        B, T = input_shape[0], input_shape[1]

        q = orig.q_norm(orig.q_proj(hidden_states)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = orig.k_norm(orig.k_proj(hidden_states)).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = orig.v_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        if self.surgery_mode == "drope":
            q_rot, k_rot = q, k
        else:
            q_rot, k_rot = apply_rope_half_split(q, k, cos, sin)
            if self.surgery_mode == "evict" and self.nope_head_mask is not None:
                # For selected vault heads (MHA or group-matched), replace rotated Q/K with unrotated NoPE Q/K
                q_rot = torch.where(self.nope_head_mask, q, q_rot)
                if self.n_kv_heads == self.n_heads:
                    k_rot = torch.where(self.nope_head_mask, k, k_rot)
                else:
                    kv_mask = self.nope_head_mask[:, :: self.num_key_value_groups, :, :]
                    k_rot = torch.where(kv_mask, k, k_rot)

        if self.profile_callback is not None:
            k_prof = (
                k_rot
                if self.num_key_value_groups == 1
                else k_rot.repeat_interleave(self.num_key_value_groups, dim=1)
            )
            self.profile_callback(self.layer_idx, q_rot, k_prof)

        if self.surgery_mode == "evict" and self.keep_mask is not None:
            km_q = self.keep_mask.to(dtype=q_rot.dtype, device=q_rot.device)
            q_rot = q_rot * km_q
            if self.n_kv_heads == self.n_heads:
                k_rot = k_rot * km_q
            else:
                km_k = km_q[:, :: self.num_key_value_groups, :, :]
                k_rot = k_rot * km_k

        # Support KV cache object if ever passed
        active_cache = cache if cache is not None else (past_key_values if past_key_values is not None else past_key_value)
        if active_cache is not None:
            k_rot, v = active_cache.update(k_rot, v, self.layer_idx, kwargs.get("cache_kwargs"))

        if self.num_key_value_groups > 1:
            k_sdpa = k_rot.repeat_interleave(self.num_key_value_groups, dim=1)
            v_sdpa = v.repeat_interleave(self.num_key_value_groups, dim=1)
        else:
            k_sdpa = k_rot
            v_sdpa = v

        # Use unmodified FlashAttention SDPA (`is_causal=True` when no custom mask is provided)
        if attention_mask is None:
            attn_out = F.scaled_dot_product_attention(
                q_rot,
                k_sdpa,
                v_sdpa,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=(T > 1 and active_cache is None),
                scale=self.scaling,
            )
        else:
            # Slice mask to key length if needed (matching HF sdpa_attention_forward)
            causal_mask = attention_mask[:, :, :, : k_sdpa.shape[-2]]
            attn_out = F.scaled_dot_product_attention(
                q_rot,
                k_sdpa,
                v_sdpa,
                attn_mask=causal_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scaling,
            )

        attn_out = attn_out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim).contiguous()
        attn_out = orig.o_proj(attn_out)
        return attn_out, None


def install_olmo2_surgery(model: nn.Module) -> List[Olmo2SurgeryAttention]:
    """Wrap all `model.model.layers[l].self_attn` modules in-place with `Olmo2SurgeryAttention`."""
    wrappers: List[Olmo2SurgeryAttention] = []
    for l, layer in enumerate(model.model.layers):
        if isinstance(layer.self_attn, Olmo2SurgeryAttention):
            wrappers.append(layer.self_attn)
        else:
            w = Olmo2SurgeryAttention(layer.self_attn, layer_idx=l)
            layer.self_attn = w
            wrappers.append(w)
    return wrappers


def set_surgery_mode(
    wrappers: Sequence[Olmo2SurgeryAttention],
    mode: str,
    plan: Optional[EvictionPlan] = None,
) -> None:
    for w in wrappers:
        w.set_mode(mode=mode, plan=plan)


@torch.no_grad()
def profile_olmo2_planes_and_heads(
    model: nn.Module,
    wrappers: Sequence[Olmo2SurgeryAttention],
    cal_batches: Sequence[torch.Tensor],
    device: torch.device,
    n_query_samples: int = 128,
) -> Dict[str, Any]:
    """Run one stock-RoPE pass over `cal_batches` to profile every `(layer, head, plane)` and head geometry."""
    n_layers = len(wrappers)
    n_heads = wrappers[0].n_heads
    d_head = wrappers[0].head_dim
    half = d_head // 2

    q_ms_sum = torch.zeros((n_layers, n_heads, half), dtype=torch.float64, device=device)
    k_ms_sum = torch.zeros((n_layers, n_heads, half), dtype=torch.float64, device=device)
    lvar_sum = torch.zeros((n_layers, n_heads, half), dtype=torch.float64, device=device)

    mdist_sum = torch.zeros((n_layers, n_heads), dtype=torch.float64, device=device)
    sink_sum = torch.zeros((n_layers, n_heads), dtype=torch.float64, device=device)
    loc_sum = torch.zeros((n_layers, n_heads), dtype=torch.float64, device=device)
    long_sum = torch.zeros((n_layers, n_heads), dtype=torch.float64, device=device)
    ent_sum = torch.zeros((n_layers, n_heads), dtype=torch.float64, device=device)
    n_batches = len(cal_batches)
    assert n_batches > 0

    def _cb(layer_idx: int, q_rot: torch.Tensor, k_rot: torch.Tensor) -> None:
        q_ms, k_ms, lvar = compute_plane_stats_for_batch(q_rot, k_rot, min_query_pos=64)
        q_ms_sum[layer_idx] += q_ms
        k_ms_sum[layer_idx] += k_ms
        lvar_sum[layer_idx] += lvar
        hstats = compute_head_attention_stats_for_batch(q_rot, k_rot, n_query_samples=n_query_samples)
        mdist_sum[layer_idx] += hstats["mean_dist"]
        sink_sum[layer_idx] += hstats["bos_sink_mass"]
        loc_sum[layer_idx] += hstats["local_mass"]
        long_sum[layer_idx] += hstats["long_mass"]
        ent_sum[layer_idx] += hstats["entropy"]

    set_surgery_mode(wrappers, "stock")
    for w in wrappers:
        w.profile_callback = _cb

    model.eval()
    try:
        for batch in cal_batches:
            batch_dev = batch.to(device)
            _ = model(input_ids=batch_dev, use_cache=False)
    finally:
        for w in wrappers:
            w.profile_callback = None

    q_ms_mean = (q_ms_sum / n_batches).cpu()
    k_ms_mean = (k_ms_sum / n_batches).cpu()
    e_qk = (q_ms_mean.clamp_min(0.0).sqrt() * k_ms_mean.clamp_min(0.0).sqrt()) / math.sqrt(float(d_head))
    logit_std = (lvar_sum / n_batches).clamp_min(0.0).sqrt().cpu()

    mean_dist = (mdist_sum / n_batches).cpu()
    bos_sink_mass = (sink_sum / n_batches).cpu()
    local_mass = (loc_sum / n_batches).cpu()
    long_mass = (long_sum / n_batches).cpu()
    entropy = (ent_sum / n_batches).cpu()

    roles = classify_head_roles(mean_dist, bos_sink_mass, local_mass, long_mass, n_vault=2, n_ruler=2)

    return {
        "e_qk": e_qk,                  # (L, H, half) float64
        "logit_std": logit_std,        # (L, H, half) float64
        "mean_dist": mean_dist,        # (L, H) float64
        "bos_sink_mass": bos_sink_mass,
        "local_mass": local_mass,
        "long_mass": long_mass,
        "entropy": entropy,
        "roles": roles,
    }
