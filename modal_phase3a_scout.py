"""Phase 3a Scout on Modal H100 (4 parallel 124M / 500M-token Seed-0 runs, ~$5.80, ~22-25 min).

Implements the pre-registered `PREREG_PHASE3A_SCOUT.md` decision gate:
  1. `split_ema2_rolesplit_qk_p2floor_60_4`     (3 vaults + Prop-2 structural non-vault floor on L0..L11)
  2. `split_ema2_rolesplit_qk_p2floor_2v_60_4`  (2 vaults + Prop-2 structural non-vault floor on L0..L11)
  3. `selective_rope_fox_dekker_60_4`           (faithful ICLR 2026 FoX + Selective RoPE + phase gate)
  4. `static_hetero_dekker_60_4` (train-cal)    (zero-val-contact train-calibrated Static +V from Role+V s0)

Evaluates every arm unprobed on:
  - 5M FineWeb-Edu, WT-103, LAMBADA OpenAI, Python 2M (All & >=12-indent)
  - Compiled H100 throughput (1k & 4k)
  - n=64 16k single-doc Q4 (raw & +vm)
  - C1b position-matched 1k/2k/4k/8k/16k + Mask2k (all_target, distant_only_bigram, non_bigram_complement)
  - D1a full-16k-clean neutral-calibrated counterfactual distant-fact recall (1k..16k, 128 pairs / 256 sides)
  - D2a/D2b exact 12x12 distant attention-mass matrix & head-selective masking at 16k

Usage:
  # Local CPU smoke test ($0):
  .venv/bin/python modal_phase3a_scout.py --local-smoke

  # Launch 4 parallel H100 scout runs on Modal (~22-25 min, ~$5.80):
  MODAL_CONFIG_PATH=.modal.toml .venv/bin/modal run modal_phase3a_scout.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))
if (_REPO_DIR / ".modal.toml").exists():
    os.environ.setdefault("MODAL_CONFIG_PATH", str(_REPO_DIR / ".modal.toml"))

import numpy as np
import torch
import torch.nn.functional as F

from bpe_124m import (
    CausalBPETransformer,
    ScaleAttentionArm,
    ScaleLMConfig,
    _fused_out_rotary_btd_fwd_op,
)
from modal_v064_closure import (
    H100_RATE_PER_SEC,
    _paired_summary,
    build_prefix_utilization_masks,
    measure_per_head_mean_rates,
)
from modal_v066_closure import _sdpa_block_local
from modal_v067_diagnostics import (
    _chunked_local_exact_sdpa,
    _finish_dekker_out,
    build_clean_counterfactual_suite,
    evaluate_d1a_calibrated,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Unified C1b (Mask2k) & D2a/D2b Helpers Using `attn.prepare_dekker_qkv_for_eval`
# ---------------------------------------------------------------------------


@torch.no_grad()
def forward_masked_local_logits_scout(
    model: CausalBPETransformer,
    idx: torch.Tensor,
    logits_positions: torch.Tensor,
    local_start: int,
    keep_sink_k: int = 0,
) -> torch.Tensor:
    """Position-matched Mask2k forward supporting all Dekker arms (including p2floor & Selective RoPE+FoX)."""
    x = model.tok_emb(idx)
    B, T, D = x.shape
    for blk in model.blocks:
        xn = blk.norm1(x)
        q_64, k_64, v_64, clock, v_rot_on, sink_kv, rho = blk.attn.prepare_dekker_qkv_for_eval(xn)
        attn_out = _sdpa_block_local(q_64, k_64, v_64, local_start=local_start, keep_sink_k=keep_sink_k, sink_kv=sink_kv)
        a_out = _finish_dekker_out(blk.attn, attn_out, clock, v_rot_on, rho, B, T, D)
        x = x + a_out
        x = x + blk.fc2(F.gelu(blk.fc1(blk.norm2(x)), approximate="tanh"))
    x = model.final_norm(x)
    return model.lm_head(x[:, logits_positions, :])


@torch.no_grad()
def evaluate_c1b_scout(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    mask_bundle: Dict[str, Any],
    horizons: Sequence[int] = (1024, 2048, 4096, 8192, 16384),
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Exact mirror of C1b (`evaluate_position_matched_and_multihorizon`) for all scout Dekker arms."""
    model.eval()
    n_docs, _ = docs_arr.shape
    seq_len = int(mask_bundle["seq_len"])
    local_start = int(mask_bundle["local_start"])
    target_len = int(mask_bundle["target_len"])
    masks = mask_bundle["masks"]

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )

    valid_horizons = [int(h) for h in horizons if target_len <= int(h) <= seq_len]
    cond_names = [f"trunc_{h}" if h < seq_len else "intact_full" for h in valid_horizons] + [
        "mismatched_full",
        "masked_local_2k_at_full",
    ]
    cond_losses: Dict[str, np.ndarray] = {c: np.zeros((n_docs, target_len), dtype=np.float64) for c in cond_names}

    def _score_native(seq_tokens: np.ndarray) -> np.ndarray:
        L = len(seq_tokens) - 1
        x = torch.from_numpy(seq_tokens[:L].astype(np.int64)).unsqueeze(0).to(device)
        y_tail = torch.from_numpy(seq_tokens[L - target_len + 1 : L + 1].astype(np.int64)).to(device)
        pos = torch.arange(L - target_len, L, device=device, dtype=torch.long)
        with amp_ctx:
            logits, _, _ = model(x, logits_positions=pos)
            tok_loss = F.cross_entropy(logits.float().squeeze(0), y_tail, reduction="none")
        return tok_loss.cpu().numpy().astype(np.float64)

    def _score_masked_full(seq_tokens: np.ndarray) -> np.ndarray:
        L = len(seq_tokens) - 1
        x = torch.from_numpy(seq_tokens[:L].astype(np.int64)).unsqueeze(0).to(device)
        y_tail = torch.from_numpy(seq_tokens[L - target_len + 1 : L + 1].astype(np.int64)).to(device)
        pos = torch.arange(L - target_len, L, device=device, dtype=torch.long)
        with amp_ctx:
            logits = forward_masked_local_logits_scout(model, x, pos, local_start=local_start, keep_sink_k=0)
            tok_loss = F.cross_entropy(logits.float().squeeze(0), y_tail, reduction="none")
        return tok_loss.cpu().numpy().astype(np.float64)

    for d in range(n_docs):
        doc = docs_arr[d]
        donor = docs_arr[(d + 1) % n_docs]
        mismatched = np.concatenate([donor[:local_start], doc[local_start:]], axis=0)
        for h in valid_horizons:
            cname = f"trunc_{h}" if h < seq_len else "intact_full"
            cond_losses[cname][d] = _score_native(doc[seq_len - h :])
        cond_losses["mismatched_full"][d] = _score_native(mismatched)
        cond_losses["masked_local_2k_at_full"][d] = _score_masked_full(doc)

    ext_masks = dict(masks)
    ext_masks["non_bigram_complement"] = ~masks["distant_only_bigram"]
    trunc2k_key = f"trunc_{2 * target_len}" if f"trunc_{2 * target_len}" in cond_losses else cond_names[0]

    buckets_out: Dict[str, Any] = {}
    for bname, bmask in ext_masks.items():
        per_doc: Dict[str, np.ndarray] = {}
        tok_means: Dict[str, Optional[float]] = {}
        total_cnt = int(bmask.sum())
        for cname, loss_mat in cond_losses.items():
            tok_means[cname] = round(float(loss_mat[bmask].mean()), 5) if total_cnt > 0 else None
            dm = np.full(n_docs, np.nan, dtype=np.float64)
            for d in range(n_docs):
                if bmask[d].any():
                    dm[d] = float(loss_mat[d, bmask[d]].mean())
            per_doc[cname] = dm
        buckets_out[bname] = {
            "total_tokens": total_cnt,
            "token_weighted_nll": tok_means,
            "paired_mismatch_minus_intact": _paired_summary(per_doc["mismatched_full"] - per_doc["intact_full"]),
            "paired_trunc2k_minus_intact": _paired_summary(per_doc[trunc2k_key] - per_doc["intact_full"]),
            "paired_masked_local_minus_intact": _paired_summary(
                per_doc["masked_local_2k_at_full"] - per_doc["intact_full"]
            ),
        }

    return {
        "n_docs": int(n_docs),
        "seq_len": seq_len,
        "local_start": local_start,
        "target_len": target_len,
        "horizons": valid_horizons,
        "buckets": buckets_out,
    }


@torch.no_grad()
def forward_head_selective_scout(
    model: CausalBPETransformer,
    idx: torch.Tensor,
    logits_positions: torch.Tensor,
    local_start: int,
    mode: str,
    target_start: int,
    collect_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
    """D2a/D2b exact distant-mass and head-selective masking for all scout Dekker arms."""
    x = model.tok_emb(idx)
    B, T, D = x.shape
    layer_stats: Optional[List[Dict[str, torch.Tensor]]] = [] if collect_stats else None

    for blk in model.blocks:
        xn = blk.norm1(x)
        attn = blk.attn
        q_64, k_64, v_64, clock, v_rot_on, sink_kv, rho = attn.prepare_dekker_qkv_for_eval(xn)
        nv = attn.n_vault_heads if attn.n_vault_heads > 0 else 0

        if mode == "mask_all_heads":
            attn_out = _sdpa_block_local(q_64, k_64, v_64, local_start=local_start, keep_sink_k=0, sink_kv=sink_kv)
            stats = None
        elif mode == "mask_vault_only" and nv > 0:
            sk_v = (sink_kv[0][:, :nv], sink_kv[1][:, :nv]) if sink_kv is not None else None
            sk_nv = (sink_kv[0][:, nv:], sink_kv[1][:, nv:]) if sink_kv is not None else None
            out_v = _sdpa_block_local(q_64[:, :nv], k_64[:, :nv], v_64[:, :nv], local_start=local_start, keep_sink_k=0, sink_kv=sk_v)
            out_nv = _sdpa_block_local(q_64[:, nv:], k_64[:, nv:], v_64[:, nv:], local_start=0, keep_sink_k=0, sink_kv=sk_nv)
            attn_out = torch.cat([out_v, out_nv], dim=1)
            stats = None
        elif mode == "mask_nonvault_only" and nv > 0:
            sk_v = (sink_kv[0][:, :nv], sink_kv[1][:, :nv]) if sink_kv is not None else None
            sk_nv = (sink_kv[0][:, nv:], sink_kv[1][:, nv:]) if sink_kv is not None else None
            out_v = _sdpa_block_local(q_64[:, :nv], k_64[:, :nv], v_64[:, :nv], local_start=0, keep_sink_k=0, sink_kv=sk_v)
            out_nv = _sdpa_block_local(q_64[:, nv:], k_64[:, nv:], v_64[:, nv:], local_start=local_start, keep_sink_k=0, sink_kv=sk_nv)
            attn_out = torch.cat([out_v, out_nv], dim=1)
            stats = None
        else:
            attn_out, stats = _chunked_local_exact_sdpa(
                q_64,
                k_64,
                v_64,
                local_start=local_start,
                target_start=target_start,
                sink_kv=sink_kv,
                vault_dist_bias=0.0,
                n_vault_heads=nv,
                collect_stats=collect_stats,
            )

        if layer_stats is not None and stats is not None:
            layer_stats.append(stats)

        a_out = _finish_dekker_out(attn, attn_out, clock, v_rot_on, rho, B, T, D)
        x = x + a_out
        x = x + blk.fc2(F.gelu(blk.fc1(blk.norm2(x)), approximate="tanh"))

    x = model.final_norm(x)
    return model.lm_head(x[:, logits_positions, :]), layer_stats


@torch.no_grad()
def evaluate_d2_scout(
    model: CausalBPETransformer,
    docs_arr: np.ndarray,
    mask_bundle: Dict[str, Any],
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Run D2a (exact 12x12 distant attention mass) + D2b (head-selective masking) on scout arms."""
    model.eval()
    n_docs, _ = docs_arr.shape
    seq_len = int(mask_bundle["seq_len"])
    local_start = int(mask_bundle["local_start"])
    target_len = int(mask_bundle["target_len"])
    target_start = seq_len - target_len
    n_layers = len(model.blocks)
    n_heads = model.blocks[0].attn.n_heads
    n_vault = model.blocks[0].attn.n_vault_heads

    ext_masks = dict(mask_bundle["masks"])
    ext_masks["non_bigram_complement"] = ~ext_masks["distant_only_bigram"]
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.startswith("cuda"))
        else torch.autocast(device_type="cpu", enabled=False)
    )

    modes = [
        ("intact_native", "native"),
        ("intact_exact", "intact_exact"),
        ("mask_all_heads", "mask_all_heads"),
    ]
    if n_vault > 0:
        modes += [("mask_vault_only", "mask_vault_only"), ("mask_nonvault_only", "mask_nonvault_only")]

    cond_losses: Dict[str, np.ndarray] = {m[0]: np.zeros((n_docs, target_len), dtype=np.float64) for m in modes}
    pos_tail = torch.arange(target_start, seq_len, device=device, dtype=torch.long)

    stat_buckets = ("all_target", "distant_only_bigram", "non_bigram_complement")
    sum_dist_mass = {b: np.zeros((n_layers, n_heads), dtype=np.float64) for b in stat_buckets}
    sum_max_dist_w = {b: np.zeros((n_layers, n_heads), dtype=np.float64) for b in stat_buckets}
    cnt_bucket = {b: 0 for b in stat_buckets}

    for d in range(n_docs):
        doc = docs_arr[d]
        x = torch.from_numpy(doc[:seq_len].astype(np.int64)).unsqueeze(0).to(device)
        y_tail = torch.from_numpy(doc[target_start + 1 : seq_len + 1].astype(np.int64)).to(device)
        with amp_ctx:
            for cname, mtype in modes:
                if mtype == "native":
                    lg, _, _ = model(x, logits_positions=pos_tail)
                    st_list = None
                else:
                    lg, st_list = forward_head_selective_scout(
                        model,
                        x,
                        pos_tail,
                        local_start=local_start,
                        mode=mtype,
                        target_start=target_start,
                        collect_stats=(mtype == "intact_exact"),
                    )
                cond_losses[cname][d] = F.cross_entropy(lg.float().squeeze(0), y_tail, reduction="none").cpu().numpy()
                if st_list is not None:
                    dm = torch.stack([s["dist_mass"].squeeze(0) for s in st_list], dim=0).cpu().numpy()
                    mw = torch.stack([s["max_dist_w"].squeeze(0) for s in st_list], dim=0).cpu().numpy()
                    for b in stat_buckets:
                        bm = ext_masks[b][d]
                        k_tok = int(bm.sum())
                        if k_tok > 0:
                            cnt_bucket[b] += k_tok
                            sum_dist_mass[b] += dm[:, :, bm].sum(axis=-1)
                            sum_max_dist_w[b] += mw[:, :, bm].sum(axis=-1)

    parity_max_diff = float(np.abs(cond_losses["intact_native"].mean(axis=1) - cond_losses["intact_exact"].mean(axis=1)).max())

    mass_summary: Dict[str, Any] = {"n_layers": n_layers, "n_heads": n_heads, "n_vault_heads": int(n_vault), "buckets": {}}
    for b in stat_buckets:
        denom = max(1, cnt_bucket[b])
        mean_dm = sum_dist_mass[b] / denom
        mean_mw = sum_max_dist_w[b] / denom
        b_out: Dict[str, Any] = {
            "total_tokens": int(cnt_bucket[b]),
            "all_heads_mean_dist_mass": round(float(mean_dm.mean()), 5),
            "per_head_layer_avg_dist_mass": [round(float(v), 5) for v in mean_dm.mean(axis=0).tolist()],
            "dist_mass_12x12": [[round(float(x), 5) for x in row] for row in mean_dm.tolist()],
            "per_head_layer_avg_max_dist_w": [round(float(v), 5) for v in mean_mw.mean(axis=0).tolist()],
        }
        if n_vault > 0:
            b_out["vault_mean_dist_mass"] = round(float(mean_dm[:, :n_vault].mean()), 5)
            b_out["nonvault_mean_dist_mass"] = round(float(mean_dm[:, n_vault:].mean()), 5)
            b_out["vault_mean_max_dist_w"] = round(float(mean_mw[:, :n_vault].mean()), 5)
            b_out["nonvault_mean_max_dist_w"] = round(float(mean_mw[:, n_vault:].mean()), 5)
        mass_summary["buckets"][b] = b_out

    interventions: Dict[str, Any] = {}
    for bname in ("all_target", "distant_only_bigram", "non_bigram_complement"):
        bmask = ext_masks[bname]
        tok_nll: Dict[str, float] = {}
        per_doc: Dict[str, np.ndarray] = {}
        for cname, _ in modes:
            tok_nll[cname] = round(float(cond_losses[cname][bmask].mean()), 5) if bmask.any() else None
            dm_arr = np.array([float(cond_losses[cname][d, bmask[d]].mean()) if bmask[d].any() else np.nan for d in range(n_docs)])
            per_doc[cname] = dm_arr
        paired: Dict[str, Any] = {}
        for cname, _ in modes:
            if cname == "intact_native":
                continue
            paired[f"{cname}_minus_intact"] = _paired_summary(per_doc[cname] - per_doc["intact_native"])
        interventions[bname] = {"total_tokens": int(bmask.sum()), "token_weighted_nll": tok_nll, "paired_vs_intact": paired}

    # Summarize learned effective lambdas & floors on p2floor arms
    learned_params: Dict[str, Any] = {}
    if hasattr(model.blocks[0].attn, "spiral_eta"):
        lams = [blk.attn.get_dekker_lambdas().detach().cpu().tolist() for blk in model.blocks]
        learned_params["lambdas_12x12"] = [[round(v, 5) for v in row] for row in lams]
        eps_list = []
        for blk in model.blocks:
            if hasattr(blk.attn, "ema_gate"):
                ep = blk.attn.ema_gate.get_epsilons()
            else:
                ep = blk.attn.get_unary_epsilons()
            eps_list.append([round(v, 4) for v in ep.detach().cpu().tolist()] if ep is not None else None)
        learned_params["eps_12x12"] = eps_list

    return {
        "n_docs": int(n_docs),
        "seq_len": seq_len,
        "local_start": local_start,
        "target_len": target_len,
        "parity_max_diff": round(parity_max_diff, 6),
        "d2a_attention_mass": mass_summary,
        "d2b_interventions": interventions,
        "learned_clock_params": learned_params,
    }


# ---------------------------------------------------------------------------
# Modal App & 4 Parallel H100 Scout Jobs
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False


SCOUT_SPECS: List[Dict[str, Any]] = [
    {
        "tag": "p2floor_3v",
        "arm": "split_ema2_rolesplit_qk_p2floor_60_4",
        "ckpt_stem": "split_ema2_rolesplit_qk_p2floor_60_4_124m_7630steps_s0",
        "traincal_donor_ckpt": None,
        "traincal_donor_arm": None,
        "has_vault_mscale": True,
    },
    {
        "tag": "p2floor_2v",
        "arm": "split_ema2_rolesplit_qk_p2floor_2v_60_4",
        "ckpt_stem": "split_ema2_rolesplit_qk_p2floor_2v_60_4_124m_7630steps_s0",
        "traincal_donor_ckpt": None,
        "traincal_donor_arm": None,
        "has_vault_mscale": True,
    },
    {
        "tag": "selective_rope_fox",
        "arm": "selective_rope_fox_dekker_60_4",
        "ckpt_stem": "selective_rope_fox_dekker_60_4_124m_7630steps_s0",
        "traincal_donor_ckpt": None,
        "traincal_donor_arm": None,
        "has_vault_mscale": False,
    },
    {
        "tag": "static_v_traincal",
        "arm": "static_hetero_dekker_60_4",
        "ckpt_stem": "static_hetero_dekker_60_4_traincal_124m_7630steps_s0",
        "traincal_donor_ckpt": "split_ema2_rolesplit_60_4_124m_7630steps_s0.pt",
        "traincal_donor_arm": "split_ema2_rolesplit_60_4",
        "has_vault_mscale": True,
    },
]


if HAS_MODAL:
    app = modal.App("state-gated-rope-phase3a-scout")
    fw_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=False)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.5.0", "triton>=3.0.0", "numpy", "scipy", "tiktoken>=0.7", "datasets", "huggingface_hub")
        .add_local_python_source("state_gated_rope")
        .add_local_file(str(_REPO_DIR / "bpe_124m.py"), "/root/bpe_124m.py")
        .add_local_file(str(_REPO_DIR / "modal_fineweb_124m.py"), "/root/modal_fineweb_124m.py")
        .add_local_file(str(_REPO_DIR / "modal_decisive_closure.py"), "/root/modal_decisive_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_reviewer2_v04_closure.py"), "/root/modal_reviewer2_v04_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_v064_closure.py"), "/root/modal_v064_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_v066_closure.py"), "/root/modal_v066_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_v067_diagnostics.py"), "/root/modal_v067_diagnostics.py")
    )

    def _load_ckpt(path: Path, arm: str, device: str = "cuda") -> CausalBPETransformer:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ScaleLMConfig(**ck["cfg"]) if "cfg" in ck and isinstance(ck["cfg"], dict) else ScaleLMConfig()
        m = CausalBPETransformer(cfg, arm=arm)
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.to(device).eval()

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=3600, scaledown_window=2)
    def run_scout_arm_h100(spec: Dict[str, Any], seed: int = 0, steps: int = 7630) -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        t0 = time.time()
        fw_vol.reload()

        import tiktoken
        from datasets import load_dataset
        from modal_decisive_closure import (
            _eval_full_disjoint_shard,
            _eval_lambada_openai,
            _eval_structured_code_stratified_fixed,
            build_bpe_indentation_tables,
        )
        from modal_fineweb_124m import (
            benchmark_throughput_tok_per_sec,
            evaluate_lm_loss,
        )
        from modal_reviewer2_v04_closure import evaluate_single_doc_16k_array

        tag = str(spec["tag"])
        arm = str(spec["arm"])
        ckpt_stem = str(spec["ckpt_stem"])
        has_vm = bool(spec["has_vault_mscale"])

        base = Path("/fw_cache/fineweb_edu_gpt2")
        ckpt_dir = Path("/fw_cache/checkpoints")
        train_mm = np.memmap(base / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(base / "val_5M.bin", dtype=np.uint16, mode="r")
        docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
        py_val = np.memmap(base / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")

        measured_rates: Optional[List[List[float]]] = None
        rate_source: Optional[str] = None
        if spec["traincal_donor_ckpt"] is not None:
            donor_path = ckpt_dir / str(spec["traincal_donor_ckpt"])
            donor_arm = str(spec["traincal_donor_arm"])
            rate_source = f"{donor_path.name} on train_505M.bin (40x32x1024 = 1.31M train tok, zero val contact)"
            print(f"[{tag}] Calibrating static rates from {rate_source}...", flush=True)
            m_src = _load_ckpt(donor_path, donor_arm, "cuda")
            measured_rates = measure_per_head_mean_rates(
                m_src, train_mm, seq_len=1024, batch_size=32, n_batches=40, device="cuda", use_bf16=True
            )
            del m_src
            torch.cuda.empty_cache()

        seq_len = 1024
        micro_bs = 32
        grad_accum = 2
        global_batch_toks = micro_bs * grad_accum * seq_len  # 65,536

        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_float32_matmul_precision("high")
        rng = np.random.default_rng(1000 + 31 * seed)

        cfg = ScaleLMConfig()
        raw_model = CausalBPETransformer(cfg, arm=arm).to("cuda")
        if measured_rates is not None:
            raw_model.set_static_clock_rates(measured_rates)
        n_params = raw_model.count_parameters()
        model_for_train = torch.compile(raw_model)

        decay_params = [p for p in raw_model.parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for p in raw_model.parameters() if p.requires_grad and p.dim() < 2]
        opt = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": 0.1},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=6e-4,
            betas=(0.9, 0.95),
            fused=True,
        )

        lr_max, lr_min = 6e-4, 6e-5
        warmup = 200
        max_start = max(1, len(train_mm) - seq_len - 2)
        amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

        loss_log: List[Dict[str, Any]] = []
        nan_skips = 0
        t_train0 = time.time()
        print(
            f"[{tag}] Training {arm} s{seed}: params={n_params:,} d_ff={raw_model.d_ff} steps={steps} ({steps*global_batch_toks/1e6:.2f}M tok)...",
            flush=True,
        )
        for step in range(1, steps + 1):
            if step <= warmup:
                lr = lr_max * (step / warmup)
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                starts = rng.integers(0, max_start, size=micro_bs)
                x_np = np.stack([train_mm[s : s + seq_len] for s in starts]).astype(np.int64)
                y_np = np.stack([train_mm[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
                x = torch.from_numpy(x_np).to("cuda")
                y = torch.from_numpy(y_np).to("cuda")
                with amp_ctx:
                    _, loss, _ = model_for_train(x, targets=y)
                assert loss is not None
                (loss / grad_accum).backward()
                step_loss += float(loss.item()) / grad_accum

            if not math.isfinite(step_loss):
                nan_skips += 1
                opt.zero_grad(set_to_none=True)
                continue

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()

            if step % 763 == 0 or step == steps:
                elapsed = round(time.time() - t_train0, 2)
                loss_log.append({"step": step, "tokens": step * global_batch_toks, "train_loss": round(step_loss, 4), "sec": elapsed})
                print(f"[{tag}] step {step}/{steps} loss={step_loss:.4f} ({elapsed:.1f}s)", flush=True)

        pretrain_sec = round(time.time() - t_train0, 2)

        # Save pure unprobed checkpoint
        ckpt_path = ckpt_dir / f"{ckpt_stem}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "tag": tag,
                "arm": arm,
                "seed": seed,
                "params": n_params,
                "d_ff": raw_model.d_ff,
                "completed_steps": steps,
                "tokens_trained": steps * global_batch_toks,
                "pretrain_sec": pretrain_sec,
                "nan_skips": nan_skips,
                "cfg": dict(cfg.__dict__),
                "static_rates": measured_rates,
                "rate_calibration_source": rate_source,
                "state_dict": {
                    k: v.detach().to(torch.bfloat16).cpu()
                    if (v.is_floating_point() and "static_rates" not in k)
                    else v.detach().cpu()
                    for k, v in raw_model.state_dict().items()
                },
            },
            ckpt_path,
        )
        fw_vol.commit()
        ckpt_hash = _sha256_file(ckpt_path)
        print(f"[{tag}] Saved {ckpt_path.name} ({pretrain_sec:.1f}s, nan_skips={nan_skips})", flush=True)

        # Reload exact persisted checkpoint for pure unprobed evals
        eval_model = _load_ckpt(ckpt_path, arm, "cuda")
        eval_model.eval()

        lm_1p31m = evaluate_lm_loss(eval_model, val_mm, seq_len=seq_len, batch_size=micro_bs, n_batches=40, device="cuda", use_bf16=True)
        fw_5m = _eval_full_disjoint_shard(eval_model, val_mm, seq_len, "cuda")
        enc = tiktoken.get_encoding("gpt2")
        tables = build_bpe_indentation_tables(enc, enc.eot_token)
        py_res = _eval_structured_code_stratified_fixed(eval_model, py_val, tables, seq_len, "cuda")
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)
        wt_res = _eval_full_disjoint_shard(eval_model, wt_tokens, seq_len, "cuda")
        lam_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        lam_res = _eval_lambada_openai(eval_model, enc, lam_rows, "cuda")

        # Throughput benchmark
        tps_1k = benchmark_throughput_tok_per_sec(model_for_train, seq_len=1024, batch_size=32, device="cuda", use_bf16=True)
        tps_4k = benchmark_throughput_tok_per_sec(model_for_train, seq_len=4096, batch_size=8, device="cuda", use_bf16=True)

        # Single-doc 16k Q4 + C1b + D1a + D2a/D2b (raw AND +vm when applicable)
        mask_bundle = build_prefix_utilization_masks(docs_16k, target_len=1024, local_len=1024, top_k_common=200)
        d1a_suite = build_clean_counterfactual_suite(
            docs_16k, enc, horizons=(1024, 2048, 4096, 8192, 16384), n_pairs=128, fact_offset=128
        )

        eval_model.set_vault_mscale(False)
        doc16k_raw = evaluate_single_doc_16k_array(eval_model, docs_16k, "cuda", use_bf16=True)
        c1b_raw = evaluate_c1b_scout(eval_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
        d1a_raw = evaluate_d1a_calibrated(eval_model, docs_16k, d1a_suite, device="cuda", use_bf16=True)
        d2_raw = evaluate_d2_scout(eval_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)

        doc16k_vm = None
        c1b_vm = None
        d1a_vm = None
        d2_vm = None
        if has_vm:
            eval_model.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
            doc16k_vm = evaluate_single_doc_16k_array(eval_model, docs_16k, "cuda", use_bf16=True)
            c1b_vm = evaluate_c1b_scout(eval_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
            d1a_vm = evaluate_d1a_calibrated(eval_model, docs_16k, d1a_suite, device="cuda", use_bf16=True)
            d2_vm = evaluate_d2_scout(eval_model, docs_16k, mask_bundle, device="cuda", use_bf16=True)
            eval_model.set_vault_mscale(False)

        wall_sec = round(time.time() - t0, 2)
        est_usd = round(wall_sec * H100_RATE_PER_SEC, 3)

        # Strip heavy per-trial arrays from D1a if desired? Keep compact summary + 16k per-trial for McNemar!
        def _compact_d1a(res: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for hkey, hval in res.items():
                if not isinstance(hval, dict):
                    out[hkey] = hval
                    continue
                hv_c = dict(hval)
                if hkey != "T16384" and "raw_trials" in hv_c:
                    hv_c.pop("raw_trials", None)
                out[hkey] = hv_c
            return out

        payload = {
            "tag": tag,
            "arm": arm,
            "seed": seed,
            "params": n_params,
            "d_ff": raw_model.d_ff,
            "steps": steps,
            "tokens_trained": steps * global_batch_toks,
            "nan_skips": nan_skips,
            "pretrain_sec": pretrain_sec,
            "wall_sec": wall_sec,
            "estimated_usd": est_usd,
            "ckpt_name": ckpt_path.name,
            "ckpt_sha256": ckpt_hash,
            "rate_calibration_source": rate_source,
            "loss_log": loss_log,
            "lm_1p31m": lm_1p31m,
            "fw_5m": fw_5m,
            "wikitext103": wt_res,
            "lambada": lam_res,
            "python_2m": py_res,
            "throughput_tok_s": {"compiled_1k": round(float(tps_1k), 1), "compiled_4k": round(float(tps_4k), 1)},
            "doc16k_raw": doc16k_raw,
            "doc16k_vm": doc16k_vm,
            "c1b_raw": c1b_raw,
            "c1b_vm": c1b_vm,
            "d1a_raw": _compact_d1a(d1a_raw),
            "d1a_vm": _compact_d1a(d1a_vm) if d1a_vm is not None else None,
            "d2_raw": d2_raw,
            "d2_vm": d2_vm,
        }
        out_vol = Path("/fw_cache/phase3a_scout") / f"{tag}_s{seed}.json"
        out_vol.parent.mkdir(parents=True, exist_ok=True)
        out_vol.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        fw_vol.commit()
        print(
            f"[DONE {tag}] wall={wall_sec:.1f}s (~${est_usd:.3f}) | FW5M={fw_5m['nll_nats']:.4f} | WT103={wt_res['ppl']:.2f} | "
            f"LAMB={lam_res['lambada_ppl']:.1f} | 16k_raw_all_2k_m_16k={c1b_raw['buckets']['all_target']['paired_trunc2k_minus_intact']['mean']:+.4f}",
            flush=True,
        )
        return payload

    @app.local_entrypoint()
    def main(steps: int = 7630, only: str = "all") -> None:
        t0 = time.time()
        selected = SCOUT_SPECS if only == "all" else [s for s in SCOUT_SPECS if s["tag"] in only.split(",")]
        assert selected, f"No scout specs matched only={only!r}"
        print(f"Spawning {len(selected)} parallel H100 Phase 3a Scout jobs (steps={steps}): {[s['tag'] for s in selected]}", flush=True)
        handles = [(s["tag"], run_scout_arm_h100.spawn(s, seed=0, steps=steps)) for s in selected]
        arms_out: Dict[str, Any] = {}
        for tag, h in handles:
            arms_out[tag] = h.get()

        total_est_usd = round(sum(v["estimated_usd"] for v in arms_out.values()), 3)
        total_wall = round(time.time() - t0, 2)

        # Evaluate pre-registered gates P3A-1..P3A-4
        gates: Dict[str, Any] = {}
        p2_candidates: List[Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
        for ptag in ("p2floor_3v", "p2floor_2v"):
            if ptag in arms_out:
                a = arms_out[ptag]
                p2_candidates.append((f"{ptag}_raw", a, a["c1b_raw"], a["d1a_raw"], a["d2_raw"]))
                if a["c1b_vm"] is not None:
                    p2_candidates.append((f"{ptag}_vm", a, a["c1b_vm"], a["d1a_vm"], a["d2_vm"]))

        # P3A-1: non-vault mean dist_mass < 0.020
        best_nv_dm = min(
            (d2["d2a_attention_mass"]["buckets"]["all_target"]["nonvault_mean_dist_mass"] for _, _, _, _, d2 in p2_candidates),
            default=1.0,
        )
        gates["P3A_1_shadow_vault_eliminated"] = {
            "pass": bool(best_nv_dm < 0.020),
            "best_nonvault_dist_mass": round(float(best_nv_dm), 5),
            "threshold": 0.020,
            "baseline_rolesplit_qk_vm": 0.171,
        }

        # P3A-2: all_target 2k-16k >= -0.021 AND bigram 2k-16k >= +0.040 AND D1a neutral both-way >= 0.50
        p2_rows = []
        for label, a, c1b, d1a, d2 in p2_candidates:
            all_2k_16k = float(c1b["buckets"]["all_target"]["paired_trunc2k_minus_intact"]["mean"])
            bg_2k_16k = float(c1b["buckets"]["distant_only_bigram"]["paired_trunc2k_minus_intact"]["mean"])
            d1a_bw = float(d1a["T16384"]["cal_neutral"]["both_way_acc"])
            nv_dm = float(d2["d2a_attention_mass"]["buckets"]["all_target"]["nonvault_mean_dist_mass"])
            p2_pass = (all_2k_16k >= -0.021) and (bg_2k_16k >= 0.040) and (d1a_bw >= 0.50)
            p2_rows.append(
                {
                    "variant": label,
                    "fw5m_nll": float(a["fw_5m"]["nll_nats"]),
                    "all_2k_minus_16k": round(all_2k_16k, 5),
                    "bigram_2k_minus_16k": round(bg_2k_16k, 5),
                    "d1a_16k_neutral_bothway": round(d1a_bw, 4),
                    "nonvault_dist_mass": round(nv_dm, 5),
                    "pass_P3A_2": bool(p2_pass),
                }
            )
        gates["P3A_2_interference_closure"] = {
            "pass": any(r["pass_P3A_2"] for r in p2_rows),
            "variants": p2_rows,
        }

        # P3A-3: vs Selective RoPE + FoX
        if "selective_rope_fox" in arms_out and p2_rows:
            srf = arms_out["selective_rope_fox"]
            srf_fw = float(srf["fw_5m"]["nll_nats"])
            srf_d1a_bw = float(srf["d1a_raw"]["T16384"]["cal_neutral"]["both_way_acc"])
            srf_bg = float(srf["c1b_raw"]["buckets"]["distant_only_bigram"]["paired_trunc2k_minus_intact"]["mean"])
            best_p2 = max(p2_rows, key=lambda r: (r["pass_P3A_2"], r["all_2k_minus_16k"] + 0.2 * r["d1a_16k_neutral_bothway"]))
            p3a3_pass = (
                (best_p2["fw5m_nll"] <= srf_fw + 0.005)
                and ((best_p2["d1a_16k_neutral_bothway"] - srf_d1a_bw) >= 0.15)
                and (best_p2["bigram_2k_minus_16k"] > srf_bg)
            )
            gates["P3A_3_vs_selective_rope_fox"] = {
                "pass": bool(p3a3_pass),
                "best_p2_variant": best_p2["variant"],
                "best_p2_fw5m": best_p2["fw5m_nll"],
                "srf_fw5m": srf_fw,
                "best_p2_d1a_16k_bw": best_p2["d1a_16k_neutral_bothway"],
                "srf_d1a_16k_bw": round(srf_d1a_bw, 4),
                "best_p2_bigram_2k_16k": best_p2["bigram_2k_minus_16k"],
                "srf_bigram_2k_16k": round(srf_bg, 5),
            }

        # P3A-4: train-calibrated Static +V
        if "static_v_traincal" in arms_out:
            sv = arms_out["static_v_traincal"]
            sv_bw_raw = float(sv["d1a_raw"]["T16384"]["cal_neutral"]["both_way_acc"])
            sv_bw_vm = float(sv["d1a_vm"]["T16384"]["cal_neutral"]["both_way_acc"]) if sv["d1a_vm"] else sv_bw_raw
            gates["P3A_4_static_v_traincal"] = {
                "pass": bool(sv["nan_skips"] == 0 and sv_bw_raw < 0.20 and sv_bw_vm < 0.20),
                "fw5m_nll": float(sv["fw_5m"]["nll_nats"]),
                "d1a_16k_bw_raw": round(sv_bw_raw, 4),
                "d1a_16k_bw_vm": round(sv_bw_vm, 4),
            }

        go_phase3 = bool(
            gates.get("P3A_1_shadow_vault_eliminated", {}).get("pass", False)
            and gates.get("P3A_2_interference_closure", {}).get("pass", False)
            and gates.get("P3A_3_vs_selective_rope_fox", {}).get("pass", False)
        )
        summary = {
            "experiment": "phase3a_scout_s0_h100",
            "prereg": "PREREG_PHASE3A_SCOUT.md",
            "steps": steps,
            "total_wall_sec": total_wall,
            "total_est_usd": total_est_usd,
            "go_full_phase3": go_phase3,
            "gates": gates,
            "arms": arms_out,
        }
        out_path = _REPO_DIR / "results" / "phase3a_scout_s0_h100.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n=== PHASE 3A SCOUT COMPLETE ({total_wall:.1f}s wall, ~${total_est_usd:.3f}) ===")
        print(f"GO FOR FULL PHASE 3: {go_phase3}")
        print(json.dumps(gates, indent=2))
        print(f"Saved: {out_path}")


def _run_local_smoke() -> None:
    """Zero-cost CPU end-to-end smoke test verifying C1b + D1a + D2a/D2b on all 4 scout arms."""
    import tiktoken

    print("Running local CPU smoke test for modal_phase3a_scout.py...", flush=True)
    torch.manual_seed(0)
    np.random.seed(0)
    enc = tiktoken.get_encoding("gpt2")
    cfg = ScaleLMConfig(vocab_size=50304, d_model=192, n_heads=12, n_layers=3, base_d_ff=256, d_gate_ema=8, param_match=False)
    docs_small = np.random.randint(100, 1000, size=(4, 129), dtype=np.int64)
    mask_bundle = build_prefix_utilization_masks(docs_small, target_len=16, local_len=16, top_k_common=10)
    d1a_suite = build_clean_counterfactual_suite(docs_small, enc, horizons=(64, 128), n_pairs=4, fact_offset=8)

    for arm in (
        "split_ema2_rolesplit_qk_p2floor_60_4",
        "split_ema2_rolesplit_qk_p2floor_2v_60_4",
        "selective_rope_fox_dekker_60_4",
        "static_hetero_dekker_60_4",
    ):
        m = CausalBPETransformer(cfg, arm=arm).eval()
        c1b = evaluate_c1b_scout(m, docs_small, mask_bundle, horizons=(32, 64, 128), device="cpu", use_bf16=False)
        d1a = evaluate_d1a_calibrated(m, docs_small, d1a_suite, device="cpu", use_bf16=False)
        assert "cal_neutral" in d1a["T128"] and "both_way_acc" in d1a["T128"]["cal_neutral"]
        d2 = evaluate_d2_scout(m, docs_small, mask_bundle, device="cpu", use_bf16=False)
        assert d2["parity_max_diff"] < 1e-4, f"{arm} D2 parity err={d2['parity_max_diff']}"
        print(
            f"  [OK] {arm:38s}: c1b_intact={c1b['buckets']['all_target']['token_weighted_nll']['intact_full']:.3f}, "
            f"d1a_bw={d1a['T128']['cal_neutral']['both_way_acc']:.2f}, d2_parity={d2['parity_max_diff']:.2e}",
            flush=True,
        )
    print("LOCAL SMOKE TEST PASSED!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local-smoke", action="store_true")
    args = p.parse_args()
    if args.local_smoke:
        _run_local_smoke()
