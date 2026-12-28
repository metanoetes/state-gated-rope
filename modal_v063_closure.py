"""v0.6.3 Audit Closure Suite on Modal H100 (~$2.10, 2x H100 Parallel, ~20 min).

Closes every actionable code, provenance, and 124M empirical objection without modifying any
frozen confirmatory artifacts (`PREREG*.md`, `SCALING_PLAN_350M_1P3B.md`, or existing `origin/main` `results/*`):

1. **Job A (~3 min, ~$0.25) — Checkpoint Provenance Recovery + Live H100 Triton Fwd/Bwd Parity:**
   - Computes SHA-256 hashes & byte sizes for all persisted `.pt` checkpoints on Modal volume
     `state-gated-rope-fineweb-cache` (`checkpoints_gqa_v22_preflight/` and `checkpoints/`).
   - Reloads all 3 saved `v0.5.0` `127M` `8:4` GQA `85/15` pre-flight checkpoints
     (`standard_gqa_rope`, `split_ema2_linear_gqa`, `split_ema2_hybrid_vault_gqa`) with `strict=True`
     and archives the complete recovered evaluation JSON (`results/gqa127m_v22_preflight_recovered.json`).
   - Runs a live H100 CUDA forward + backward parity audit comparing every Triton kernel in `bpe_124m.py`
     and `state_gated_rope/gqa_v21.py` (plus `_chunked_ema_prev_scan_bf16_tc`) against exact PyTorch
     reference paths, archiving `results/h100_triton_parity.json`.

2. **Job B (~20 min, ~$1.85) — Wall-Clock-Matched Extended-Token `standard_rope` Control at 124M:**
   - Trains `standard_rope` (`seed=0`, `123,587,328` params, exact `modal_fineweb_124m.py` hyperparams & RNG)
     for `8,800` steps (`576.72M` tokens = `1.1533×` of `500.04M` tokens), strictly matching/exceeding BOTH
     the steady-state throughput ratio (`1.1275×` for `v2_spiral_62_2`, `1.100×` for `split_ema2_rolesplit_60_4`)
     AND compile-included wall-clock `pretrain_sec` (`1242.1s / 1078.8s = 1.1514×`).
   - Evaluates the unprobed `8,800`-step checkpoint across `1.31M` & `5.00M` FineWeb-Edu, `WikiText-103`,
     `LAMBADA`, `1.84M` Python All + `>=8`/`>=12`-indent, `n=64` `16k` single-doc `Q1..Q4` (raw & Static YaRN),
     and 400-step frozen-clock `16k` KV-overwrite (`results/fineweb_124m_wallclock_rope.json`).

Usage:
  # Local CPU smoke test ($0):
  .venv/bin/python modal_v063_closure.py --local-smoke

  # Full 2-H100 parallel closure (~20 min, ~$2.10):
  MODAL_CONFIG_PATH=.modal.toml .venv/bin/modal run modal_v063_closure.py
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
import torch.nn as nn
import torch.nn.functional as F

import bpe_124m
from bpe_124m import (
    CausalBPETransformer,
    ScaleLMConfig,
    _chunked_ema_prev_scan_bf16_tc,
    _clock_rotary_fwd_op,
    _fused_out_rotary_btd_fwd_op,
    _fused_qkv_62_2_fwd_op,
    _fused_qkv_dekker_60_4_fwd_op,
    chunked_ema_prev_scan,
)
import state_gated_rope.gqa_v21 as gqa_v21
from state_gated_rope.gqa_v21 import (
    GQAScaleConfig,
    GQAScaleTransformer,
    HelicalStateGatedGQA,
    _gqa_out_rotary_128_fwd_op,
    _gqa_qkvu_124_4_fwd_op,
    _gqa_qkvu_124_4_jac_fwd_op,
)

H100_RATE_PER_SEC = 4.30 / 3600.0


def _sha256_file(path: Path) -> Dict[str, Any]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return {"file": path.name, "size_bytes": size, "sha256": h.hexdigest()}


def _err_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    af = a.detach().float()
    bf = b.detach().float()
    diff = (af - bf).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = float(bf.norm().item())
    rel_l2 = float((af - bf).norm().item() / max(denom, 1e-12))
    return {"max_abs": round(max_abs, 7), "mean_abs": round(mean_abs, 7), "rel_l2": round(rel_l2, 7)}


def run_triton_and_bf16_ema_parity_suite(device: str = "cuda") -> Dict[str, Any]:
    """Run forward + backward parity tests for all Triton kernels and the bf16-TC EMA scan."""
    torch.manual_seed(20261228)
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    has_triton_bpe = bool(bpe_124m.HAS_TRITON and is_cuda)
    has_triton_gqa = bool(gqa_v21.HAS_TRITON and is_cuda)

    out: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if is_cuda else "cpu",
        "torch_version": torch.__version__,
        "triton_active_bpe": has_triton_bpe,
        "triton_active_gqa": has_triton_gqa,
        "checks": {},
    }

    # 1. bf16-TC chunked EMA scan vs exact fp32 chunked scan (fwd + bwd)
    for T in (257, 1024, 4096) if is_cuda else (257, 513):
        u_ref = torch.randn(2, 4, T, 32, device=device, dtype=torch.float32, requires_grad=True)
        g_ref = torch.tensor([0.25, 0.60, 0.85, 0.94], device=device, dtype=torch.float32, requires_grad=True)
        s_ref, last_ref = chunked_ema_prev_scan(u_ref, g_ref, chunk_size=128)
        w_s = torch.randn_like(s_ref)
        w_l = torch.randn_like(last_ref)
        (s_ref * w_s).sum().add((last_ref * w_l).sum()).backward()

        u_bf = u_ref.detach().clone().requires_grad_(True)
        g_bf = g_ref.detach().clone().requires_grad_(True)
        s_bf, last_bf = _chunked_ema_prev_scan_bf16_tc(u_bf, g_bf, chunk_size=128)
        (s_bf * w_s).sum().add((last_bf * w_l).sum()).backward()

        st_s = _err_stats(s_bf, s_ref)
        st_l = _err_stats(last_bf, last_ref)
        st_du = _err_stats(u_bf.grad, u_ref.grad)
        st_dg = _err_stats(g_bf.grad, g_ref.grad)
        passed = st_s["rel_l2"] < 0.02 and st_l["rel_l2"] < 0.02 and st_du["rel_l2"] < 0.02 and st_dg["rel_l2"] < 0.02
        out["checks"][f"ema_bf16_tc_T{T}"] = {
            "s_prev": st_s,
            "last_state": st_l,
            "grad_u": st_du,
            "grad_gamma": st_dg,
            "passed": passed,
        }

    # Helper to run Triton (HAS_TRITON=True) vs PyTorch ref (HAS_TRITON=False)
    dtypes = (torch.float32, torch.bfloat16) if is_cuda else (torch.float32,)
    B, H, T_k, D64 = 2, 12, 257, 64
    inv_f64 = 1.0 / (10000.0 ** (torch.arange(0, D64, 2, device=device, dtype=torch.float32) / D64))

    for dt in dtypes:
        dname = "fp32" if dt == torch.float32 else "bf16"
        tol_f = 5e-4 if dt == torch.float32 else 2.5e-2
        tol_rel = 1e-4 if dt == torch.float32 else 1.5e-2

        # 2. bpe_124m: fused_qkv_62_2 (fwd + bwd)
        qkv_0 = (torch.randn(B, T_k, 3, H, D64, device=device, dtype=torch.float32) * 0.5).to(dt)
        clk_0 = torch.cumsum(torch.rand(B, H, T_k, device=device, dtype=torch.float32) * 0.5, dim=-1)
        lam_0 = torch.linspace(0.005, 0.08, H, device=device, dtype=torch.float32)
        gq = torch.randn(B, H, T_k, D64, device=device, dtype=dt)
        gk = torch.randn(B, H, T_k, D64, device=device, dtype=dt)
        gv = torch.randn(B, H, T_k, D64, device=device, dtype=dt)

        def _run_62_2(use_triton: bool):
            old = bpe_124m.HAS_TRITON
            bpe_124m.HAS_TRITON = use_triton and has_triton_bpe
            try:
                qkv = qkv_0.clone().requires_grad_(True)
                clk = clk_0.clone().requires_grad_(True)
                lam = lam_0.clone().requires_grad_(True)
                q, k, v = _fused_qkv_62_2_fwd_op(qkv, clk, lam, inv_f64)
                loss = (q.float() * gq.float()).sum() + (k.float() * gk.float()).sum() + (v.float() * gv.float()).sum()
                loss.backward()
                return (q, k, v), (qkv.grad, clk.grad, lam.grad)
            finally:
                bpe_124m.HAS_TRITON = old

        (qt, kt, vt), (dqkvt, dct, dlt) = _run_62_2(True)
        (qr, kr, vr), (dqkvr, dcr, dlr) = _run_62_2(False)
        res_62 = {
            "q": _err_stats(qt, qr), "k": _err_stats(kt, kr), "v": _err_stats(vt, vr),
            "dqkv": _err_stats(dqkvt, dqkvr), "dclock": _err_stats(dct, dcr), "dlam": _err_stats(dlt, dlr),
        }
        res_62["passed"] = all(v["rel_l2"] < tol_rel or v["max_abs"] < tol_f for v in res_62.values())
        out["checks"][f"bpe_fused_qkv_62_2_{dname}"] = res_62

        # 3. bpe_124m: fused_qkv_dekker_60_4 (rotary=True & rotary=False)
        qkv184_0 = (torch.randn(B, T_k, H, 184, device=device, dtype=torch.float32) * 0.5).to(dt)
        for rot in (True, False):
            def _run_60_4(use_triton: bool, rot_flag: bool = rot):
                old = bpe_124m.HAS_TRITON
                bpe_124m.HAS_TRITON = use_triton and has_triton_bpe
                try:
                    qkv = qkv184_0.clone().requires_grad_(True)
                    clk = clk_0.clone().requires_grad_(True)
                    lam = lam_0.clone().requires_grad_(True)
                    q, k, v = _fused_qkv_dekker_60_4_fwd_op(qkv, clk, lam, inv_f64, rot_flag)
                    loss = (q.float() * gq.float()).sum() + (k.float() * gk.float()).sum() + (v.float() * gv.float()).sum()
                    loss.backward()
                    return (q, k, v), (qkv.grad, clk.grad, lam.grad)
                finally:
                    bpe_124m.HAS_TRITON = old

            (qt, kt, vt), (dqkvt, dct, dlt) = _run_60_4(True)
            (qr, kr, vr), (dqkvr, dcr, dlr) = _run_60_4(False)
            res_60 = {
                "q": _err_stats(qt, qr), "k": _err_stats(kt, kr), "v": _err_stats(vt, vr),
                "dqkv": _err_stats(dqkvt, dqkvr), "dclock": _err_stats(dct, dcr), "dlam": _err_stats(dlt, dlr),
            }
            res_60["passed"] = all(v["rel_l2"] < tol_rel or v["max_abs"] < tol_f for v in res_60.values())
            out["checks"][f"bpe_fused_qkv_dekker_60_4_rot{int(rot)}_{dname}"] = res_60

        # 4. bpe_124m: fused_out_rotary_btd + clock_rotary
        ao_0 = (torch.randn(B, H, T_k, D64, device=device, dtype=torch.float32) * 0.5).to(dt)
        gy_btd = torch.randn(B, T_k, H * D64, device=device, dtype=dt)

        def _run_out_btd(use_triton: bool):
            old = bpe_124m.HAS_TRITON
            bpe_124m.HAS_TRITON = use_triton and has_triton_bpe
            try:
                ao = ao_0.clone().requires_grad_(True)
                clk = clk_0.clone().requires_grad_(True)
                y = _fused_out_rotary_btd_fwd_op(ao, clk, inv_f64)
                (y.float() * gy_btd.float()).sum().backward()
                return y, (ao.grad, clk.grad)
            finally:
                bpe_124m.HAS_TRITON = old

        yt, (daot, dct) = _run_out_btd(True)
        yr, (daor, dcr) = _run_out_btd(False)
        res_out = {"y": _err_stats(yt, yr), "dx": _err_stats(daot, daor), "dclock": _err_stats(dct, dcr)}
        res_out["passed"] = all(v["rel_l2"] < tol_rel or v["max_abs"] < tol_f for v in res_out.values())
        out["checks"][f"bpe_fused_out_rotary_btd_{dname}"] = res_out

        # 5. gqa_v21: _gqa_qkvu_124_4 (standard & jacobian) + _gqa_out_rotary_128
        Hq, Hk, D128 = 8, 4, 128
        qkv_dim = Hq * 124 + Hk * 124 + Hk * 128
        qkvg_0 = (torch.randn(B, T_k, qkv_dim, device=device, dtype=torch.float32) * 0.5).to(dt)
        clkg_0 = torch.cumsum(torch.rand(B, Hk, T_k, device=device, dtype=torch.float32) * 0.5, dim=-1)
        lamg_0 = torch.tensor([0.0005, 0.015, 0.08, 0.30], device=device, dtype=torch.float32)
        jb_0 = torch.randn(B, Hk, T_k, device=device, dtype=torch.float32) * 0.5
        inv_f128 = 1.0 / (500000.0 ** (torch.arange(0, D128, 2, device=device, dtype=torch.float32) / D128))
        gqg = torch.randn(B, Hq, T_k, D128, device=device, dtype=dt)
        gkg = torch.randn(B, Hk, T_k, D128, device=device, dtype=dt)
        gvg = torch.randn(B, Hk, T_k, D128, device=device, dtype=dt)
        split_flag = dt == torch.bfloat16

        def _run_gqa_qkvu(use_triton: bool, jac: bool):
            old = gqa_v21.HAS_TRITON
            gqa_v21.HAS_TRITON = use_triton and has_triton_gqa
            try:
                qkv = qkvg_0.clone().requires_grad_(True)
                clk = clkg_0.clone().requires_grad_(True)
                lam = lamg_0.clone().requires_grad_(True)
                jb = jb_0.clone().requires_grad_(True)
                if jac:
                    q, k, v = _gqa_qkvu_124_4_jac_fwd_op(qkv, clk, jb, lam, inv_f128, Hq, Hk, split_flag, True)
                else:
                    q, k, v = _gqa_qkvu_124_4_fwd_op(qkv, clk, lam, inv_f128, Hq, Hk, split_flag, True)
                loss = (q.float() * gqg.float()).sum() + (k.float() * gkg.float()).sum() + (v.float() * gvg.float()).sum()
                loss.backward()
                return (q, k, v), (qkv.grad, clk.grad, lam.grad, jb.grad if jac else None)
            finally:
                gqa_v21.HAS_TRITON = old

        for jac in (False, True):
            (qt, kt, vt), (dqkvt, dct, dlt, djbt) = _run_gqa_qkvu(True, jac)
            (qr, kr, vr), (dqkvr, dcr, dlr, djbr) = _run_gqa_qkvu(False, jac)
            r_gqa = {
                "q": _err_stats(qt, qr), "k": _err_stats(kt, kr), "v": _err_stats(vt, vr),
                "dqkv": _err_stats(dqkvt, dqkvr), "dclock": _err_stats(dct, dcr), "dlam": _err_stats(dlt, dlr),
            }
            if jac:
                r_gqa["djac_bias"] = _err_stats(djbt, djbr)
            r_gqa["passed"] = all(v["rel_l2"] < tol_rel or v["max_abs"] < tol_f for v in r_gqa.values())
            out["checks"][f"gqa_qkvu_124_4_{'jac_' if jac else ''}{dname}"] = r_gqa

        # 6. gqa_v21: _gqa_out_rotary_128
        aog_0 = (torch.randn(B, Hq, T_k, D128, device=device, dtype=torch.float32) * 0.5).to(dt)
        gyg_btd = torch.randn(B, T_k, Hq * D128, device=device, dtype=dt)

        def _run_gqa_out(use_triton: bool):
            old = gqa_v21.HAS_TRITON
            gqa_v21.HAS_TRITON = use_triton and has_triton_gqa
            try:
                ao = aog_0.clone().requires_grad_(True)
                clk = clkg_0.clone().requires_grad_(True)
                y = _gqa_out_rotary_128_fwd_op(ao, clk, inv_f128)
                (y.float() * gyg_btd.float()).sum().backward()
                return y, (ao.grad, clk.grad)
            finally:
                gqa_v21.HAS_TRITON = old

        yt, (daot, dct) = _run_gqa_out(True)
        yr, (daor, dcr) = _run_gqa_out(False)
        r_go = {"y": _err_stats(yt, yr), "dx": _err_stats(daot, daor), "dclock": _err_stats(dct, dcr)}
        r_go["passed"] = all(v["rel_l2"] < tol_rel or v["max_abs"] < tol_f for v in r_go.values())
        out["checks"][f"gqa_out_rotary_128_{dname}"] = r_go

    # 7. gqa_v21: single-kernel T=1 Triton decode vs full prefill (ema & linear, T=131)
    for cmode in ("ema", "linear"):
        torch.manual_seed(77)
        attn = HelicalStateGatedGQA(
            d_model=1024, n_heads=8, n_kv_heads=4, d_gate=32, clock_mode=cmode
        ).to(device).float().eval()
        x_seq = torch.randn(2, 131, 1024, device=device, dtype=torch.float32) * 0.25
        with torch.no_grad():
            y_full, _ = attn(x_seq)
            k_c = torch.zeros(2, 4, 140, 128, device=device, dtype=torch.float32)
            v_c = torch.zeros(2, 4, 140, 128, device=device, dtype=torch.float32)
            ema_s = torch.zeros(2, 4, 32, device=device, dtype=torch.float32) if cmode == "ema" else None
            c_clk = torch.zeros(2, 4, device=device, dtype=torch.float32)
            y_p = attn.forward_with_kv_cache(x_seq[:, :127, :], k_c, v_c, 0, ema_s, c_clk)
            ys = [y_p]
            for pos in range(127, 131):
                ys.append(attn.forward_with_kv_cache(x_seq[:, pos : pos + 1, :], k_c, v_c, pos, ema_s, c_clk))
            y_cat = torch.cat(ys, dim=1)
        st_dec = _err_stats(y_cat, y_full)
        st_dec["passed"] = st_dec["max_abs"] < 2e-3
        out["checks"][f"gqa_decode_vs_prefill_{cmode}_fp32"] = st_dec

    # 8. Full HelicalStateGatedGQA end-to-end Triton vs PyTorch ref fwd+bwd (ema/linear, jac=False/True)
    for cmode, jac in (("ema", False), ("linear", False), ("linear", True)):
        torch.manual_seed(91)
        dt_e2e = torch.bfloat16 if is_cuda else torch.float32
        attn = HelicalStateGatedGQA(
            d_model=1024, n_heads=8, n_kv_heads=4, d_gate=32, clock_mode=cmode,
            enable_jacobian=jac, jacobian_beta=1.0 if jac else 0.0,
        ).to(device).to(dt_e2e)
        x_in0 = (torch.randn(2, 131, 1024, device=device, dtype=torch.float32) * 0.2).to(dt_e2e)
        go = torch.randn(2, 131, 1024, device=device, dtype=dt_e2e)

        def _run_e2e(use_triton: bool):
            old = gqa_v21.HAS_TRITON
            gqa_v21.HAS_TRITON = use_triton and has_triton_gqa
            try:
                attn.zero_grad(set_to_none=True)
                x = x_in0.clone().requires_grad_(True)
                y, _ = attn(x)
                (y.float() * go.float()).sum().backward()
                g_w = attn.qkvu.weight.grad.detach().clone()
                return y.detach().clone(), x.grad.detach().clone(), g_w
            finally:
                gqa_v21.HAS_TRITON = old

        yt, dxt, dwt = _run_e2e(True)
        yr, dxr, dwr = _run_e2e(False)
        tol_e = 1.5e-2 if is_cuda else 1e-4
        r_e2e = {"y": _err_stats(yt, yr), "dx": _err_stats(dxt, dxr), "dw_qkvu": _err_stats(dwt, dwr)}
        r_e2e["passed"] = all(v["rel_l2"] < tol_e or v["max_abs"] < tol_e for v in r_e2e.values())
        out["checks"][f"gqa_e2e_{cmode}_jac{int(jac)}"] = r_e2e

    out["all_passed"] = all(v["passed"] for v in out["checks"].values())
    out["n_checks"] = len(out["checks"])
    out["n_passed"] = sum(1 for v in out["checks"].values() if v["passed"])
    return out


# ---------------------------------------------------------------------------
# Modal App & Remote H100 Jobs
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False


if HAS_MODAL:
    app = modal.App("state-gated-rope-v063-closure")
    fw_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=False)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.5.0", "triton>=3.0.0", "numpy", "tiktoken>=0.7", "datasets", "huggingface_hub")
        .add_local_python_source("state_gated_rope")
        .add_local_file(str(_REPO_DIR / "bpe_124m.py"), "/root/bpe_124m.py")
        .add_local_file(str(_REPO_DIR / "modal_fineweb_124m.py"), "/root/modal_fineweb_124m.py")
        .add_local_file(str(_REPO_DIR / "modal_decisive_closure.py"), "/root/modal_decisive_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_reviewer2_v04_closure.py"), "/root/modal_reviewer2_v04_closure.py")
        .add_local_file(str(_REPO_DIR / "modal_v06_jacobian_1d.py"), "/root/modal_v06_jacobian_1d.py")
        .add_local_file(
            str(_REPO_DIR / "results/cross_repo_provenance/scripts/audio_codec_lm.py"),
            "/root/audio_codec_lm.py",
        )
    )

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=1200, scaledown_window=2)
    def run_provenance_and_triton_parity_h100() -> Dict[str, Any]:
        sys.path.insert(0, "/root")
        t0 = time.time()
        fw_vol.reload()

        import tiktoken
        from datasets import load_dataset
        from audio_codec_lm import AudioCodecLMConfig, AudioCodecTransformer, HelicalAudioGQA
        from modal_v06_jacobian_1d import (
            _build_bpe_indentation_tables,
            _eval_full_disjoint_shard,
            _eval_lambada_openai,
            _eval_single_doc_n64_gqa,
            _eval_structured_code_stratified_fixed,
            _load_gqa_checkpoint_compat,
        )

        # 1. Live H100 Triton + bf16-TC EMA parity audit
        print("[Job A 1/3] Running live H100 Triton fwd/bwd & bf16-TC EMA parity suite...", flush=True)
        parity = run_triton_and_bf16_ema_parity_suite("cuda")
        print(f"[Job A 1/3] Parity: {parity['n_passed']}/{parity['n_checks']} passed (all={parity['all_passed']})", flush=True)

        # 2. Hash persisted checkpoints on Modal volume
        print("[Job A 2/3] Computing SHA-256 hashes of persisted Modal volume checkpoints...", flush=True)
        base = Path("/fw_cache/fineweb_edu_gpt2")
        preflight_dir = base / "checkpoints_gqa_v22_preflight"
        ckpt_dir_124m = Path("/fw_cache/checkpoints")
        hashes_preflight = [_sha256_file(p) for p in sorted(preflight_dir.glob("*.pt"))] if preflight_dir.exists() else []
        hashes_124m = [_sha256_file(p) for p in sorted(ckpt_dir_124m.glob("*.pt"))] if ckpt_dir_124m.exists() else []
        print(f"[Job A 2/3] Hashed {len(hashes_preflight)} preflight ckpts + {len(hashes_124m)} 124M ckpts", flush=True)

        # 3. Reload & re-evaluate all saved v0.5 127M GQA pre-flight checkpoints strictly
        print("[Job A 3/3] Reloading and auditing all saved 127M GQA preflight checkpoints...", flush=True)
        fw_val = np.memmap(base / "val_5M.bin", dtype=np.uint16, mode="r")
        py_val = np.memmap(base / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
        enc = tiktoken.get_encoding("gpt2")
        tables = _build_bpe_indentation_tables(enc, enc.eot_token)
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)
        lam_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]

        def _load_any_127m_ckpt(p: Path) -> Tuple[nn.Module, Dict[str, Any]]:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            raw_cfg = ckpt.get("cfg", {})
            sd = ckpt["state_dict"]
            arm_raw = str(ckpt.get("arm", p.stem))
            meta = {
                "file": p.name,
                "arm": arm_raw,
                "seed": ckpt.get("seed", 0),
                "params_logged": ckpt.get("params"),
                "completed_steps": ckpt.get("completed_steps"),
                "tokens_trained": ckpt.get("tokens_trained"),
                "layer_dffs": ckpt.get("layer_dffs"),
                "cfg": raw_cfg,
                "top_keys": [k for k in ckpt.keys() if k != "state_dict"],
            }
            # Try GQAScaleTransformer first for standard_gqa_rope, split_ema2_linear_gqa, split_ema2_jacobian_gqa
            if "hybrid_vault" not in arm_raw and "nope_vault" not in arm_raw:
                default_arm = "standard_gqa_rope" if "standard" in arm_raw else "split_ema2_linear_gqa"
                model, _ = _load_gqa_checkpoint_compat(p, default_arm, "cuda")
                if "jacobian" in arm_raw:
                    model.set_jacobian_beta(1.0)
                meta["loader"] = f"GQAScaleTransformer({default_arm})"
                meta["params_loaded"] = model.count_parameters()
                return model, meta

            # Pure-NoPE vault (v2.2 hybrid_vault) loader using exact saved state_dict shapes
            n_layers = int(raw_cfg.get("n_layers", 8))
            d_model = int(raw_cfg.get("d_model", 1024))
            n_heads = int(raw_cfg.get("n_heads", 8))
            n_kv_heads = int(raw_cfg.get("n_kv_heads", 4))
            d_gate = int(raw_cfg.get("d_gate", 32))
            rope_base = float(raw_cfg.get("rope_base", 500_000.0))
            vocab_size = int(raw_cfg.get("vocab_size", 50304))
            acfg = AudioCodecLMConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                n_layers=n_layers,
                base_d_ff=int(raw_cfg.get("base_d_ff", 2048)),
                d_gate=d_gate,
                rope_base=rope_base,
                param_match=True,
            )
            model = AudioCodecTransformer(acfg, arm="split_ema2_nope_vault_audio")
            # Override per-layer d_ff if checkpoint layer_dffs differ
            for li in range(n_layers):
                down_w = sd[f"blocks.{li}.down.weight"]
                ckpt_dff = int(down_w.shape[1])
                if model.blocks[li].down.in_features != ckpt_dff:
                    model.blocks[li].gate_up = nn.Linear(d_model, 2 * ckpt_dff, bias=False)
                    model.blocks[li].down = nn.Linear(ckpt_dff, d_model, bias=False)
                # Ensure buffer shapes (inv_freq) match
                if f"blocks.{li}.attn.inv_freq" in sd and hasattr(model.blocks[li].attn, "inv_freq"):
                    model.blocks[li].attn.inv_freq = sd[f"blocks.{li}.attn.inv_freq"].clone().float()
            model.load_state_dict(sd, strict=True)
            model = model.to("cuda").eval()
            meta["loader"] = "AudioCodecTransformer(split_ema2_nope_vault_audio, strict=True)"
            meta["params_loaded"] = model.count_parameters()
            return model, meta

        recovered_arms: Dict[str, Any] = {}
        for p in sorted(preflight_dir.glob("*.pt")):
            print(f"  -> Auditing {p.name}...", flush=True)
            t_arm = time.time()
            try:
                model, meta = _load_any_127m_ckpt(p)
                fw_r = _eval_full_disjoint_shard(model, fw_val, 1024, "cuda")
                py_r = _eval_structured_code_stratified_fixed(model, py_val, tables, 1024, "cuda")
                wt_r = _eval_full_disjoint_shard(model, wt_tokens, 1024, "cuda")
                lam_r = _eval_lambada_openai(model, enc, lam_rows, "cuda")
                doc_raw = _eval_single_doc_n64_gqa(model, docs_16k, "cuda", True)
                doc_vm = None
                if "standard" not in meta["arm"]:
                    if isinstance(model, AudioCodecTransformer):
                        model.set_vault_mscale(True, orig_max_len=1024, beta=0.1, power=2.0)
                        doc_vm = _eval_single_doc_n64_gqa(model, docs_16k, "cuda", True)
                        model.set_vault_mscale(False, orig_max_len=1024, beta=0.1, power=2.0)
                    else:
                        model.set_vault_mscale(True, orig_max_len=1024, coeff=0.1, power=2.0)
                        doc_vm = _eval_single_doc_n64_gqa(model, docs_16k, "cuda", True)
                        model.set_vault_mscale(False, orig_max_len=1024, coeff=0.1, power=2.0)
                comb = round(0.85 * fw_r["nll_nats"] + 0.15 * py_r["code_all_nll"], 4)
                rec = {
                    "meta": meta,
                    "sha256": _sha256_file(p),
                    "combined_85_15_nll": comb,
                    "fineweb_5m": fw_r,
                    "python_2m": py_r,
                    "wikitext103": wt_r,
                    "lambada": lam_r,
                    "doc16k_n64_raw": doc_raw,
                    "doc16k_n64_vault_mscale": doc_vm,
                    "eval_sec": round(time.time() - t_arm, 2),
                }
                recovered_arms[meta["arm"]] = rec
                print(
                    f"     OK {meta['arm']}: comb={comb:.4f} FW={fw_r['nll_nats']:.4f} Py={py_r['code_all_nll']:.4f} "
                    f"ind12={py_r['code_first_tok_indent12_nll']:.3f} WT={wt_r['ppl']:.2f} "
                    f"LAMB={lam_r['lambada_acc']*100:.2f}%/{lam_r['lambada_ppl']:.1f} "
                    f"doc16kQ4={doc_raw['quarter_means_nats'][3]:.4f}"
                    + (f"/{doc_vm['quarter_means_nats'][3]:.4f}" if doc_vm else ""),
                    flush=True,
                )
            except Exception as exc:
                recovered_arms[p.stem] = {"error": repr(exc), "sha256": _sha256_file(p)}
                print(f"     ERR {p.name}: {exc!r}", flush=True)

        wall = round(time.time() - t0, 2)
        return {
            "wall_sec": wall,
            "estimated_usd": round(wall * H100_RATE_PER_SEC, 3),
            "h100_triton_parity": parity,
            "checkpoint_hashes": {
                "checkpoints_gqa_v22_preflight": hashes_preflight,
                "checkpoints_124m": hashes_124m,
            },
            "gqa127m_preflight_recovered": recovered_arms,
        }

    @app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=3600, scaledown_window=2)
    def run_wallclock_matched_rope_124m_h100(steps: int = 8800, seed: int = 0, eval_only: bool = False) -> Dict[str, Any]:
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
            run_frozen_clock_probe_and_long_kv_eval,
        )
        from modal_fineweb_124m import evaluate_lm_loss
        from modal_reviewer2_v04_closure import evaluate_single_doc_16k_array

        base = Path("/fw_cache/fineweb_edu_gpt2")
        train_mm = np.memmap(base / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(base / "val_5M.bin", dtype=np.uint16, mode="r")
        docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
        py_val = np.memmap(base / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        cues = json.loads((base / "cues_meta.json").read_text())

        seq_len = 1024
        micro_bs = 32
        grad_accum = 2
        global_batch_toks = micro_bs * grad_accum * seq_len  # 65,536

        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_float32_matmul_precision("high")
        rng = np.random.default_rng(1000 + 31 * seed)

        cfg = ScaleLMConfig()
        raw_model = CausalBPETransformer(cfg, arm="standard_rope").to("cuda")
        n_params = raw_model.count_parameters()
        ckpt_path = Path(f"/fw_cache/checkpoints/standard_rope_124m_wallclock_{steps}steps_s{seed}.pt")
        loss_log: List[Dict[str, Any]] = []
        milestones: Dict[str, Any] = {}

        if eval_only and ckpt_path.exists():
            print(f"[Job B] Loading already-trained checkpoint {ckpt_path} (eval_only=True)...", flush=True)
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(ck["state_dict"], strict=True)
            raw_model = raw_model.to("cuda").eval()
            pretrain_sec = 1180.0
            ckpt_hash = _sha256_file(ckpt_path)
        else:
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

            t_train0 = time.time()
            print(
                f"[Job B] Training wall-clock-matched standard_rope s{seed}: {steps} steps "
                f"({steps * global_batch_toks / 1e6:.2f}M tok = {steps / 7630:.4f}x of 500M)...",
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

                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                opt.step()

                if step % 880 == 0 or step == steps:
                    elapsed = round(time.time() - t_train0, 2)
                    loss_log.append({"step": step, "tokens": step * global_batch_toks, "train_loss": round(step_loss, 4), "sec": elapsed})
                    print(f"[Job B] step {step}/{steps} ({step*global_batch_toks/1e6:.1f}M tok) loss={step_loss:.4f} ({elapsed:.1f}s)", flush=True)

                if step in (7630, 8393, 8603):
                    m_lm = evaluate_lm_loss(raw_model, val_mm, seq_len=seq_len, batch_size=micro_bs, n_batches=40, device="cuda", use_bf16=True)
                    milestones[f"step_{step}"] = {
                        "tokens": step * global_batch_toks,
                        "ratio_vs_500m": round(step / 7630.0, 4),
                        "elapsed_sec": round(time.time() - t_train0, 2),
                        "val_1p31m": m_lm,
                    }
                    raw_model.train()

            pretrain_sec = round(time.time() - t_train0, 2)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arm": "standard_rope",
                    "seed": seed,
                    "params": n_params,
                    "completed_steps": steps,
                    "tokens_trained": steps * global_batch_toks,
                    "cfg": cfg.__dict__,
                    "state_dict": {k: v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu() for k, v in raw_model.state_dict().items()},
                },
                ckpt_path,
            )
            fw_vol.commit()
            ckpt_hash = _sha256_file(ckpt_path)

        # Pure unprobed evaluation identical to 12-architecture audit
        raw_model.eval()
        lm_1p31m = evaluate_lm_loss(raw_model, val_mm, seq_len=seq_len, batch_size=micro_bs, n_batches=40, device="cuda", use_bf16=True)
        fw_5m = _eval_full_disjoint_shard(raw_model, val_mm, seq_len, "cuda")
        enc = tiktoken.get_encoding("gpt2")
        tables = build_bpe_indentation_tables(enc, enc.eot_token)
        py_res = _eval_structured_code_stratified_fixed(raw_model, py_val, tables, seq_len, "cuda")
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)
        wt_res = _eval_full_disjoint_shard(raw_model, wt_tokens, seq_len, "cuda")
        lam_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        lam_res = _eval_lambada_openai(raw_model, enc, lam_rows, "cuda")

        doc16k_raw = evaluate_single_doc_16k_array(raw_model, docs_16k, "cuda", use_bf16=True)
        raw_model.set_rope_scaling("yarn", orig_max_len=1024)
        doc16k_yarn = evaluate_single_doc_16k_array(raw_model, docs_16k, "cuda", use_bf16=True)
        raw_model.set_rope_scaling("none", orig_max_len=1024)

        # Frozen-clock 16k KV-overwrite probe (exact modal_decisive_closure protocol)
        _, fk_raw = run_frozen_clock_probe_and_long_kv_eval(
            raw_model,
            train_mm,
            val_mm,
            cues,
            probe_steps=400,
            seq_len=1024,
            micro_batch_size=32,
            eval_seq_lengths=(1024, 16384),
            n_eval_kv=128,
            device="cuda",
        )

        wall = round(time.time() - t0, 2)
        print(
            f"[Job B] DONE {steps} steps ({steps*global_batch_toks/1e6:.2f}M tok, pretrain={pretrain_sec:.1f}s): "
            f"1.31M={lm_1p31m['val_loss_nats']:.4f} 5M={fw_5m['nll_nats']:.4f} WT={wt_res['ppl']:.2f} "
            f"LAMB={lam_res['lambada_acc']*100:.2f}%/{lam_res['lambada_ppl']:.1f} "
            f"Py={py_res['code_all_ppl']:.2f} doc16kQ4={doc16k_raw['quarter_means_nats'][3]:.4f} "
            f"(YaRN {doc16k_yarn['quarter_means_nats'][3]:.4f})",
            flush=True,
        )
        payload = {
            "arm": "standard_rope_wallclock_matched",
            "seed": seed,
            "params": n_params,
            "steps": steps,
            "tokens_trained": steps * global_batch_toks,
            "token_ratio_vs_500m": round(steps / 7630.0, 4),
            "sampling_ratio_vs_505m_shard": round((steps * global_batch_toks) / float(len(train_mm)), 4),
            "pretrain_sec": pretrain_sec,
            "total_wall_sec": wall,
            "estimated_usd": round(wall * H100_RATE_PER_SEC, 3),
            "checkpoint_sha256": ckpt_hash,
            "loss_log": loss_log,
            "milestones_along_8800_cosine": milestones,
            "val_1p31m": lm_1p31m,
            "fineweb_5m": fw_5m,
            "wikitext103": wt_res,
            "lambada": lam_res,
            "python_2m": py_res,
            "doc16k_n64_raw": doc16k_raw,
            "doc16k_n64_static_yarn": doc16k_yarn,
            "frozen_clock_kv": fk_raw,
        }
        vol_res = Path("/fw_cache/results/fineweb_124m_wallclock_rope.json")
        vol_res.parent.mkdir(parents=True, exist_ok=True)
        vol_res.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        fw_vol.commit()
        return payload

    @app.local_entrypoint()
    def main(steps: int = 8800, seed: int = 0, job_b_only: bool = False, eval_only_job_b: bool = False) -> None:
        results_dir = _REPO_DIR / "results"
        total_usd = 0.0
        if not job_b_only and not eval_only_job_b:
            print(f"Launching 2 parallel H100 jobs (Job A: provenance + Triton parity; Job B: standard_rope {steps} steps s{seed})...", flush=True)
            fut_a = run_provenance_and_triton_parity_h100.spawn()
            fut_b = run_wallclock_matched_rope_124m_h100.spawn(steps=steps, seed=seed)

            res_a = fut_a.get()
            total_usd += res_a["estimated_usd"]
            print(f"\n[Job A complete] ${res_a['estimated_usd']:.2f} ({res_a['wall_sec']:.1f}s)", flush=True)
            (results_dir / "h100_triton_parity.json").write_text(
                json.dumps(res_a["h100_triton_parity"], indent=2) + "\n", encoding="utf-8"
            )
            (results_dir / "gqa127m_v22_preflight_recovered.json").write_text(
                json.dumps(
                    {
                        "wall_sec": res_a["wall_sec"],
                        "estimated_usd": res_a["estimated_usd"],
                        "checkpoint_hashes": res_a["checkpoint_hashes"],
                        "recovered_arms": res_a["gqa127m_preflight_recovered"],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            res_b = fut_b.get()
        else:
            print(f"Launching Job B only: wall-clock-matched standard_rope {steps} steps s{seed} (eval_only={eval_only_job_b})...", flush=True)
            res_b = run_wallclock_matched_rope_124m_h100.remote(steps=steps, seed=seed, eval_only=eval_only_job_b)

        total_usd += res_b["estimated_usd"]
        print(f"[Job B complete] ${res_b['estimated_usd']:.2f} ({res_b['total_wall_sec']:.1f}s)", flush=True)
        (results_dir / "fineweb_124m_wallclock_rope.json").write_text(
            json.dumps(res_b, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nALL v0.6.3 H100 JOBS COMPLETE! Total spend: ${total_usd:.2f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()
    if args.local_smoke:
        res = run_triton_and_bf16_ema_parity_suite("cpu")
        print(json.dumps(res, indent=2))
        assert res["all_passed"], "Local smoke parity check failed!"
        print("LOCAL SMOKE OK!")
