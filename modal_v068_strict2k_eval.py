"""Eval-only strict-2k-exclusion C1b unification across all persisted v0.6.6 124M checkpoints (~90s, ~$0.15).

Re-evaluates every Table 2 & Table 3 model from `v066_position_matched_2k_16k.json` under the exact
same leakage-free `strict_2k_exclusion=True` mask (`11,645` distant-only bigram tokens = `17.77%`,
`53,891` complement tokens = `82.23%`) used in `phase3a_scout_s0_h100.json`, so 100% of models in
Tables 2 & 3 share one unified, zero-leakage target bucket definition.

Writes `results/v068_strict_2k_unified_c1b.json` without touching any frozen `origin/main` JSONs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))
if (_REPO_DIR / ".modal.toml").exists():
    os.environ.setdefault("MODAL_CONFIG_PATH", str(_REPO_DIR / ".modal.toml"))

import modal

app = modal.App("state-gated-rope-v068-strict2k-eval")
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
)


@app.function(image=image, gpu="H100", volumes={"/fw_cache": fw_vol}, timeout=1200, scaledown_window=2)
def eval_strict2k_all_v066_h100() -> Dict[str, Any]:
    import numpy as np
    import torch

    sys.path.insert(0, "/root")
    from bpe_124m import CausalBPETransformer, ScaleLMConfig
    from modal_v064_closure import H100_RATE_PER_SEC, build_prefix_utilization_masks
    from modal_v066_closure import evaluate_position_matched_and_multihorizon

    t0 = time.time()
    fw_vol.reload()
    base = Path("/fw_cache/fineweb_edu_gpt2")
    ckpt_dir = Path("/fw_cache/checkpoints")
    docs_16k = np.load(base / "val_single_doc_16k_n64.npy")
    mask_bundle = build_prefix_utilization_masks(
        docs_16k, target_len=1024, local_len=1024, top_k_common=200, strict_2k_exclusion=True
    )

    def _load(path: Path, arm: str) -> CausalBPETransformer:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ScaleLMConfig(**ck["cfg"]) if "cfg" in ck and isinstance(ck["cfg"], dict) else ScaleLMConfig()
        m = CausalBPETransformer(cfg, arm=arm)
        m.load_state_dict(ck["state_dict"], strict=True)
        return m.to("cuda").eval()

    specs: List[Tuple[str, str, str, Optional[str]]] = [
        ("standard_rope_s0", "standard_rope", "standard_rope_124m_7630steps_s0.pt", None),
        ("standard_rope_static_yarn_s0", "standard_rope", "standard_rope_124m_7630steps_s0.pt", "yarn"),
        ("fox_dekker_scalar_s0", "fox_dekker_scalar", "fox_dekker_scalar_124m_7630steps_s0.pt", None),
        ("fixed_spiral_62_2_s0", "fixed_spiral_62_2", "fixed_spiral_62_2_124m_7630steps_s0.pt", None),
        ("split_ema2_rolesplit_60_4_s0", "split_ema2_rolesplit_60_4", "split_ema2_rolesplit_60_4_124m_7630steps_s0.pt", None),
        ("split_ema2_rolesplit_qk_60_4_s0", "split_ema2_rolesplit_qk_60_4", "split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt", None),
        ("split_ema2_rolesplit_qk_60_4_vault_mscale_s0", "split_ema2_rolesplit_qk_60_4", "split_ema2_rolesplit_qk_60_4_124m_7630steps_s0.pt", "vault_mscale"),
        ("static_hetero_dekker_qk_60_4_s0", "static_hetero_dekker_qk_60_4", "static_hetero_dekker_qk_60_4_124m_7630steps_s0.pt", None),
        ("static_hetero_dekker_qk_60_4_vault_mscale_s0", "static_hetero_dekker_qk_60_4", "static_hetero_dekker_qk_60_4_124m_7630steps_s0.pt", "vault_mscale"),
        ("split_ema2_rolesplit_qk_sink_60_4_vault_mscale_s0", "split_ema2_rolesplit_qk_sink_60_4", "split_ema2_rolesplit_qk_sink_60_4_124m_7630steps_s0.pt", "vault_mscale"),
    ]

    models_out: Dict[str, Any] = {}
    for label, arm, fname, mode in specs:
        p = ckpt_dir / fname
        if not p.exists():
            print(f"  [WARN] Missing {p}", flush=True)
            continue
        m = _load(p, arm)
        if mode == "yarn":
            m.set_rope_scaling("yarn", orig_max_len=1024)
        elif mode == "vault_mscale":
            m.set_vault_mscale(True, orig_max_len=1024, coeff=0.1)
        res = evaluate_position_matched_and_multihorizon(
            m, docs_16k, mask_bundle, horizons=(1024, 2048, 4096, 8192, 16384), device="cuda", use_bf16=True
        )
        models_out[label] = res
        b_all = res["buckets"]["all_target"]
        b_bi = res["buckets"]["distant_only_bigram"]
        b_nc = res["buckets"]["non_bigram_complement"]
        print(
            f"  [strict2k] {label:48s} | all 2k={b_all['token_weighted_nll']['trunc_2048']:.4f} "
            f"16k={b_all['token_weighted_nll']['intact_full']:.4f} "
            f"mask2k={b_all['token_weighted_nll']['masked_local_2k_at_full']:.4f} | "
            f"bg(tok)={b_bi['token_weighted_nll']['intact_full']-b_bi['token_weighted_nll']['trunc_2048']:+.4f} "
            f"bg(doc)={-b_bi['paired_trunc2k_minus_intact']['mean']:+.4f} "
            f"p={b_bi['paired_trunc2k_minus_intact']['p_two_sided']:.2e} | "
            f"nc(tok)={b_nc['token_weighted_nll']['intact_full']-b_nc['token_weighted_nll']['trunc_2048']:+.4f}",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    wall = round(time.time() - t0, 2)
    return {
        "strict_2k_exclusion": True,
        "wall_sec": wall,
        "estimated_usd": round(wall * H100_RATE_PER_SEC, 3),
        "bucket_token_counts": mask_bundle["bucket_token_counts"],
        "models": models_out,
    }


@app.local_entrypoint()
def main() -> None:
    res = eval_strict2k_all_v066_h100.remote()
    out = _REPO_DIR / "results" / "v068_strict_2k_unified_c1b.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved {out} (wall={res['wall_sec']}s, est_usd=${res['estimated_usd']})")
