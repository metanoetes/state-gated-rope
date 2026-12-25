"""Role-Split `v2.1` 124M Synthesis Closure Suite on Modal H100 (`~$4.20`, 2x H100 Parallel).

Closes the single remaining untrained `124M` datapoint between Table 3 (`124M` 9-checkpoint audit, where
all-head unconditional floors in `v21_floor_dekker_60_4` and `split_ema2_unary10_dekker_60_4` eroded `16k`
untouched recall to `29.7%–30.5%`, and uniform zero-bias `L2–L11` linear clocks trailed on `LAMBADA` at `156.2`)
and our `1.2B` GQA `v2.1` role-split architecture (`state_gated_rope/gqa_v21.py`):

Trains TWO strictly parameter-matched `123.57M–123.59M`-parameter (`500M`-token, `7,630` steps, `seed=0`)
role-split synthesis arms in parallel on 2x H100, saving pure unprobed `bf16` checkpoints and running the
identical Decisive Audit (`5.0M` FineWeb, `WikiText-103`, `LAMBADA`, `1.84M` Python indentation, `bf16` KV
decode top-1 agreement, `CUDAGraph` decode, `4k/8k/16k` unprobed PPL, and **100%-frozen-clock `1k/4k/8k/16k`
KV-overwrite & untouched recall**):

1. `v21_rolesplit_dekker_60_4` (`d_ff = 2928`): Hard-masks `eps_h == 0.0` on vault heads `h = 0..2` paired
   with `lambda_0 = 5e-4` so near-NoPE global vault wires never leak floor ticks across `16k` tokens, while
   retaining multi-timescale discourse floors (`0.004..0.045`) and uncapped syntactic/indentation ruler heads
   (`[0.35, 0.85]`).
2. `split_ema2_rolesplit_60_4` (`d_ff = 3082`, `5.2x` smaller recurrent KV state): `L0–L1` `v21_rolesplit_dekker_60_4`
   + `L2–L11` multi-timescale `unary_multibias_dekker_60_4` (`[-4.5..-3.5]` vault wires, `[-1.5..0.25]` discourse,
   `[1.2, 2.0]` syntactic rulers, `lambda_0 = 5e-4`).

Leaves all frozen confirmatory files (`PREREG*.md`, `results/decisive_closure_124m.*`, and existing baseline arms)
100% untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
    ScaleLMConfig,
    build_bpe_kv_overwrite_batch,
    summarize_deep_clock_hierarchy,
)
from modal_decisive_closure import (
    _benchmark_cudagraph_decode,
    _check_bf16_prefill_vs_decode_agreement,
    _eval_full_disjoint_shard,
    _eval_lambada_openai,
    _eval_structured_code_stratified_fixed,
    _load_saved_checkpoint,
    build_bpe_indentation_tables,
    run_frozen_clock_probe_and_long_kv_eval,
)
from modal_fineweb_124m import (
    H100_RATE_PER_SEC,
    benchmark_throughput_tok_per_sec,
    evaluate_bpe_long_context_kv,
    evaluate_per_position_lm_loss,
    train_and_evaluate_bpe_arm,
)

ROLESPLIT_ARMS = [
    "v21_rolesplit_dekker_60_4",
    "split_ema2_rolesplit_60_4",
]


def format_rolesplit_closure_md(payload: Dict[str, Any], prior_decisive: Dict[str, Any] | None = None) -> str:
    lines: List[str] = []
    lines.append("# State-Gated RoPE — Role-Split `v2.1` 124M Synthesis Closure (`500M` Tokens/Arm on H100)\n")
    lines.append(f"- Total H100 spend for role-split synthesis closure: **`${payload['estimated_total_usd']:.2f}`**\n")

    if payload.get("new_500m_runs"):
        lines.append("## 1. 2 New Role-Split 500M-Token 124M Runs (`seed=0`, `123.57M–123.59M` Matched Params)\n")
        lines.append(
            "| Arm (`s0`, `500M` tok) | Params | `d_ff` | Val Loss (`1.31M`) | `T=1024` tok/s | `T=4096` tok/s | "
            "`T=4096` Unfrozen Prose Over/Unt. | `T=4096` Boiler Over/Unt. |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in payload["new_500m_runs"]:
            kv = r["kv_long_context"]
            tp = r["throughput"]
            lines.append(
                f"| `{r['arm']}` | `{r['params']:,d}` | `{r['d_ff']}` | `{r['lm_metrics']['val_loss_nats']:.4f}` | "
                f"`{tp['tok_per_sec_T1024']:,.0f}` | `{tp['tok_per_sec_T4096']:,.0f}` | "
                f"`{kv['T4096_prose_overwritten_acc']:.3f} / {kv['T4096_prose_untouched_acc']:.3f}` | "
                f"`{kv['T4096_boilerplate_overwritten_acc']:.3f} / {kv['T4096_boilerplate_untouched_acc']:.3f}` |"
            )
        lines.append("")

    lines.append("## 2. Role-Split Synthesis vs. Prior 9-Checkpoint Baselines (Unprobed + 100%-Frozen-Clock `16k` Audit)\n")
    lines.append(
        "| Model (`s0` unprobed) | `d_ff` | Full `5M` FW (`PPL`) | `WT-103` (`PPL`) | `LAMBADA` Acc (`PPL`) | "
        "Python All (`PPL`) | 1st-Tok `>=12`-Ind | `>=4` Rep | Frozen-Clock `16k` Prose Over/Unt. | Frozen-Clock `16k` Boiler Over/Unt. | `16k` Stream / Doc `Q4` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _emit_row(a: str, d: Dict[str, Any], fk: Dict[str, Any], q4_str: str, bold: bool = False) -> None:
        tag = f"**`{a}`**" if bold else f"`{a}`"
        lines.append(
            f"| {tag} | `{d['d_ff']}` | `{d['fineweb_full_5M_nll']:.4f}` (`{d['fineweb_full_5M_ppl']:.2f}`) | "
            f"`{d['wikitext103_ppl']:.2f}` | `{d['lambada_acc']*100:.2f}%` (`{d['lambada_ppl']:.1f}`) | "
            f"`{d['code_all_nll']:.4f}` (`{d['code_all_ppl']:.2f}`) | `{d['code_first_tok_indent12_nll']:.4f}` | "
            f"`{d['code_after_rep4_bpe_nll']:.4f}` | "
            f"`{fk['T16384_prose_overwritten_acc']:.3f} / {fk['T16384_prose_untouched_acc']:.3f}` | "
            f"`{fk['T16384_boilerplate_overwritten_acc']:.3f} / {fk['T16384_boilerplate_untouched_acc']:.3f}` | "
            f"{q4_str} |"
        )

    if prior_decisive is not None:
        p_audit = prior_decisive["decisive_audit"]
        p_pm = p_audit["per_model_benchmarks"]
        p_fk = p_audit["frozen_clock_kv_1k_4k_8k_16k"]
        known_q4 = {
            "standard_rope": "`6.671 / 6.212`",
            "fox_dekker_scalar": "`3.318 / 3.326`",
            "fixed_spiral_62_2": "`3.385 / 3.432`",
            "unary_spiral_dekker_60_4": "`3.370 / 3.370`",
            "v2_spiral_62_2": "`3.391 / 3.397`",
            "v2_spiral_dekker_60_4": "`3.367 / 3.380`",
            "v21_floor_dekker_60_4": "`3.384 / 3.391`",
            "hybrid_dekker_60_4": "`3.395 / 3.375`",
            "split_ema2_unary10_dekker_60_4": "`3.365 / 3.361`",
        }
        for ref_arm in (
            "standard_rope",
            "fox_dekker_scalar",
            "v2_spiral_dekker_60_4",
            "v21_floor_dekker_60_4",
            "split_ema2_unary10_dekker_60_4",
        ):
            if ref_arm in p_pm and ref_arm in p_fk:
                _emit_row(ref_arm, p_pm[ref_arm], p_fk[ref_arm], known_q4.get(ref_arm, "—"), bold=False)

    for a in ROLESPLIT_ARMS:
        if a not in payload["per_model_benchmarks"]:
            continue
        d = payload["per_model_benchmarks"][a]
        fk = payload["frozen_clock_kv_1k_4k_8k_16k"][a]
        t16 = payload["horizon_4k_8k_16k"]["T16384"][a]
        sq4 = t16["stream_quarter_means_nats"][3]
        dq4 = t16["single_doc_quarter_means_nats"][3]
        _emit_row(a, d, fk, f"`{sq4:.3f} / {dq4:.3f}`", bold=True)

    lines.append("")
    lines.append("## 3. Frozen-Clock Multi-Key KV-Overwrite Trajectory (`1k -> 4k -> 8k -> 16k`)\n")
    lines.append("| Role-Split Model (100% Frozen Clock) | `1k` Prose Over/Unt. | `4k` Prose Over/Unt. | `8k` Prose Over/Unt. | `16k` Prose Over/Unt. | `16k` Boiler Over/Unt. |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for a, fk in payload["frozen_clock_kv_1k_4k_8k_16k"].items():
        lines.append(
            f"| **`{a}`** | `{fk['T1024_prose_overwritten_acc']:.3f} / {fk['T1024_prose_untouched_acc']:.3f}` | "
            f"`{fk['T4096_prose_overwritten_acc']:.3f} / {fk['T4096_prose_untouched_acc']:.3f}` | "
            f"`{fk['T8192_prose_overwritten_acc']:.3f} / {fk['T8192_prose_untouched_acc']:.3f}` | "
            f"`{fk['T16384_prose_overwritten_acc']:.3f} / {fk['T16384_prose_untouched_acc']:.3f}` | "
            f"`{fk['T16384_boilerplate_overwritten_acc']:.3f} / {fk['T16384_boilerplate_untouched_acc']:.3f}` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_local_smoke() -> None:
    """Verify role-split zero-floor vault invariant, multi-bias linear clocks, KV-cache parity, and frozen-clock 0-drift on CPU."""
    cfg_124m = ScaleLMConfig()
    with torch.device("meta"):
        p_std = CausalBPETransformer(cfg_124m, arm="standard_rope").count_parameters()
        for arm in ROLESPLIT_ARMS:
            m_meta = CausalBPETransformer(cfg_124m, arm=arm)
            spread = abs(m_meta.count_parameters() - p_std) / p_std
            assert spread < 2e-4, f"{arm} 124M spread too large: {spread}"
            print(f"[smoke] 124M {arm}: d_ff={m_meta.d_ff}, params={m_meta.count_parameters():,d} (spread={spread:.6e})")

    cfg_mini = ScaleLMConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=4, base_d_ff=128, d_gate_ema=16, d_gate_gram=6)
    rng = np.random.default_rng(123)
    fake_train = rng.integers(5, 180, size=4096, dtype=np.uint16)
    fake_val = rng.integers(5, 180, size=4096, dtype=np.uint16)
    cues = {
        "keys": list(range(180, 192)),
        "vals": list(range(192, 204)),
        "prefix": [210, 211],
        "assign": [212],
        "query": [213, 211],
    }

    for arm in ROLESPLIT_ARMS:
        m = CausalBPETransformer(cfg_mini, arm=arm).eval()
        # Check hard-zero floor on Layer 0 head 0 and high ruler floor on head H-1
        eps0 = m.blocks[0].attn.ema_gate.get_epsilons()
        assert eps0 is not None
        assert eps0[0].item() == 0.0, f"Expected hard-zero floor on head 0, got {eps0[0].item()}"
        assert abs(eps0[-1].item() - 0.85) < 1e-3, f"Expected ~0.85 ruler floor on head H-1, got {eps0[-1].item()}"
        if arm == "split_ema2_rolesplit_60_4":
            b_deep = m.blocks[2].attn.unary_gate.bias.detach()
            assert abs(b_deep[0].item() - (-4.5)) < 1e-4 and abs(b_deep[-1].item() - 2.0) < 1e-4

        # Check parallel prefill == incremental T=1 KV-cache decode
        seq = torch.randint(5, 180, (2, 24))
        with torch.no_grad():
            full_logits, _, _ = m(seq, targets=seq)
            cache = m.init_kv_cache(2, 24, device="cpu", dtype=torch.float32)
            pref = m.forward_with_kv_cache(seq[:, :10], cache, return_all_logits=True)
            steps = [pref] + [m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False) for t in range(10, 24)]
            diff = (full_logits - torch.cat(steps, dim=1)).abs().max().item()
            assert diff < 2e-5, f"{arm} KV-cache mismatch: {diff}"

        # Check frozen-clock zero-drift probe
        _, fk = run_frozen_clock_probe_and_long_kv_eval(
            unprobed_model=m,
            train_tokens=fake_train,
            val_tokens=fake_val,
            cue_bundle=cues,
            probe_steps=3,
            seq_len=160,
            micro_batch_size=4,
            eval_seq_lengths=(160, 320),
            n_eval_kv=8,
            device="cpu",
        )
        assert fk["frozen_clock_params"] > 0
        print(f"[smoke] {arm} KV-cache diff={diff:.2e}, frozen_params={fk['frozen_clock_params']} OK")


try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False

if HAS_MODAL:
    app = modal.App("state-gated-rope-rolesplit-closure")
    data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "datasets", "numpy", "huggingface_hub")
        .add_local_python_source("bpe_124m")
        .add_local_python_source("modal_fineweb_124m")
        .add_local_python_source("modal_decisive_closure")
    )

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=7200)
    def train_and_audit_rolesplit_arm(
        arm: str,
        seed: int = 0,
        max_arm_seconds: float = 2400.0,
        force_retrain: bool = False,
    ) -> Dict[str, Any]:
        """Train (or resume saved 7,630-step pure unprobed checkpoint) AND run full unprobed + frozen-clock `16k` audit on H100."""
        import tiktoken
        from datasets import load_dataset

        t_total0 = time.time()
        data_vol.reload()
        cache_dir = Path("/cache/fineweb_edu_gpt2")
        train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        cues = json.loads((cache_dir / "cues_meta.json").read_text())

        cfg = ScaleLMConfig(
            vocab_size=50304,
            d_model=768,
            n_heads=12,
            n_layers=12,
            base_d_ff=3072,
            rope_base=10000.0,
            d_gate_ema=32,
            d_gate_gram=8,
            param_match=True,
        )
        ckpt_path = Path(f"/cache/checkpoints/{arm}_124m_7630steps_s{seed}.pt")
        if ckpt_path.exists() and not force_retrain:
            torch.set_float32_matmul_precision("high")
            ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            print(
                f"[{arm}] Resuming saved {ckpt_obj['completed_steps']}-step pure unprobed H100 checkpoint "
                f"(val_loss={ckpt_obj['lm_metrics']['val_loss_nats']:.4f})",
                flush=True,
            )
            raw_m = CausalBPETransformer(cfg, arm=arm).to("cuda")
            raw_m.load_state_dict(
                {k: v.float() if v.is_floating_point() else v for k, v in ckpt_obj["state_dict"].items()},
                strict=True,
            )
            s_np = np.stack([val_mm[i * 1024 : (i + 1) * 1024] for i in range(8)]).astype(np.int64)
            b_set = set(int(t) for t in cues["boundary_tokens"])
            prev_p = np.isin(s_np[:, :-1], list(b_set))
            b_mask = np.concatenate([np.ones((8, 1), dtype=np.float32), prev_p.astype(np.float32)], axis=1)
            clock_diag = summarize_deep_clock_hierarchy(
                raw_m,
                sample_tokens=torch.from_numpy(s_np).to("cuda"),
                boundary_mask=torch.from_numpy(b_mask).to("cuda"),
            )
            comp_m = torch.compile(raw_m)
            tps_1k = benchmark_throughput_tok_per_sec(comp_m, seq_len=1024, batch_size=32, device="cuda", use_bf16=True)
            tps_1k_e = benchmark_throughput_tok_per_sec(raw_m, seq_len=1024, batch_size=16, device="cuda", use_bf16=True)
            tps_4k = benchmark_throughput_tok_per_sec(comp_m, seq_len=4096, batch_size=8, device="cuda", use_bf16=True)
            tps_4k_e = benchmark_throughput_tok_per_sec(raw_m, seq_len=4096, batch_size=4, device="cuda", use_bf16=True)

            # Standard 400-step unfrozen Gate-B2 probe on raw_m copy (ckpt_path on disk stays pure unprobed!)
            decay_p = [p for p in raw_m.parameters() if p.requires_grad and p.dim() >= 2]
            nodecay_p = [p for p in raw_m.parameters() if p.requires_grad and p.dim() < 2]
            opt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
                lr=2e-4,
                betas=(0.9, 0.95),
                fused=True,
            )
            rng = np.random.default_rng(1000 + 31 * seed)
            max_s = max(1, len(train_mm) - 1026)
            raw_m.train()
            amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            for p_step in range(1, 401):
                opt.zero_grad(set_to_none=True)
                starts = rng.integers(0, max_s, size=16)
                x_lm = torch.from_numpy(np.stack([train_mm[s : s + 1024] for s in starts]).astype(np.int64)).to("cuda")
                y_lm = torch.from_numpy(np.stack([train_mm[s + 1 : s + 1025] for s in starts]).astype(np.int64)).to("cuda")
                f_mode = "prose" if (p_step % 2 == 1) else "boilerplate"
                q_split = "overwritten" if (p_step % 3 != 0) else "untouched"
                p_len, p_upd = (256, 4) if p_step <= 150 else (1024, 10)
                x_kv, y_kv, _ = build_bpe_kv_overwrite_batch(
                    filler_tokens=train_mm,
                    key_tokens=cues["keys"],
                    val_tokens=cues["vals"],
                    cue_prefix=cues["prefix"],
                    cue_assign=cues["assign"],
                    cue_query=cues["query"],
                    batch_size=16,
                    target_seq_len=p_len,
                    n_keys=8,
                    n_updates=p_upd,
                    filler_mode=f_mode,
                    query_split=q_split,
                    rng=rng,
                    device="cuda",
                )
                with amp_ctx:
                    _, loss_lm, _ = raw_m(x_lm, targets=y_lm)
                    logits_kv, _, _ = raw_m(x_kv)
                    loss_kv = F.cross_entropy(logits_kv[:, -1, :], y_kv)
                    assert loss_lm is not None
                    (0.5 * loss_lm + 0.5 * loss_kv).backward()
                torch.nn.utils.clip_grad_norm_(raw_m.parameters(), 1.0)
                opt.step()
            kv_unfrozen = evaluate_bpe_long_context_kv(
                raw_m,
                val_tokens=val_mm,
                cue_bundle=cues,
                seq_lengths=(1024, 2048, 4096),
                batch_size=16,
                n_eval=256,
                device="cuda",
                use_bf16=True,
            )
            del raw_m, comp_m, opt
            torch.cuda.empty_cache()
            train_res = {
                "arm": arm,
                "seed": seed,
                "params": int(ckpt_obj["params"]),
                "d_ff": int(ckpt_obj["d_ff"]),
                "completed_steps": int(ckpt_obj["completed_steps"]),
                "tokens_trained": int(ckpt_obj["tokens_trained"]),
                "lm_metrics": ckpt_obj["lm_metrics"],
                "per_position_lm_unprobed": ckpt_obj["per_position_lm_unprobed"],
                "checkpoint_path": str(ckpt_path),
                "throughput": {
                    "tok_per_sec_T1024": tps_1k,
                    "tok_per_sec_T4096": tps_4k,
                    "eager_tok_per_sec_T1024": tps_1k_e,
                    "eager_tok_per_sec_T4096": tps_4k_e,
                },
                "kv_long_context": kv_unfrozen,
                "clock_hierarchy": clock_diag,
            }
        else:
            train_res = train_and_evaluate_bpe_arm(
                arm=arm,
                cfg=cfg,
                train_tokens=train_mm,
                val_tokens=val_mm,
                cue_bundle=cues,
                boundary_token_ids=cues["boundary_tokens"],
                steps=7630,
                probe_steps=400,
                seq_len=1024,
                micro_batch_size=32,
                grad_accum=2,
                eval_seq_lengths=(1024, 2048, 4096),
                n_eval_kv=256,
                seed=seed,
                device="cuda",
                max_arm_seconds=max_arm_seconds,
                checkpoint_path=ckpt_path,
            )
            data_vol.commit()

        # Immediately audit the pure unprobed checkpoint on the same H100 (maximizing 2-GPU parallelism!)
        t_aud0 = time.time()
        enc = tiktoken.get_encoding("gpt2")
        indent_tables = build_bpe_indentation_tables(enc, enc.eot_token)
        lambada_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)

        m = _load_saved_checkpoint(ckpt_path, "cuda")
        m.set_rope_scaling("none", 1024)

        code_res = _eval_structured_code_stratified_fixed(m, code_mm, indent_tables, 1024, "cuda")
        fw5m = _eval_full_disjoint_shard(m, val_mm, 1024, "cuda")
        wt = _eval_full_disjoint_shard(m, wt_tokens, 1024, "cuda")
        lam = _eval_lambada_openai(m, enc, lambada_rows, "cuda")
        bf16_kv = _check_bf16_prefill_vs_decode_agreement(m, val_mm, "cuda")
        dec_b1 = _benchmark_cudagraph_decode(m, batch_size=1, prefill_len=1024, gen_len=256, device="cuda")
        dec_b32 = _benchmark_cudagraph_decode(m, batch_size=32, prefill_len=1024, gen_len=256, device="cuda")

        benchmarks = {
            "d_ff": m.d_ff,
            "params": m.count_parameters(),
            "fineweb_full_5M_nll": fw5m["nll_nats"],
            "fineweb_full_5M_ppl": fw5m["ppl"],
            "wikitext103_nll": wt["nll_nats"],
            "wikitext103_ppl": wt["ppl"],
            **lam,
            **code_res,
            **bf16_kv,
            "cudagraph_B1_tok_s": dec_b1["cudagraph_tok_per_sec"],
            "cudagraph_B32_tok_s": dec_b32["cudagraph_tok_per_sec"],
        }

        horizons: Dict[str, Any] = {}
        for T_ext, n_seqs, bs in [(4096, 128, 4), (8192, 64, 2), (16384, 32, 1)]:
            horizons[f"T{T_ext}"] = evaluate_per_position_lm_loss(
                m, val_mm, seq_len=T_ext, batch_size=bs, n_seqs=n_seqs, device="cuda", use_bf16=True
            )

        _, frozen_kv = run_frozen_clock_probe_and_long_kv_eval(
            unprobed_model=m,
            train_tokens=train_mm,
            val_tokens=val_mm,
            cue_bundle=cues,
            probe_steps=400,
            seq_len=1024,
            micro_batch_size=32,
            eval_seq_lengths=(1024, 4096, 8192, 16384),
            n_eval_kv=128,
            device="cuda",
        )
        audit_sec = round(time.time() - t_aud0, 2)
        total_sec = round(time.time() - t_total0, 2)
        result_obj = {
            "arm": arm,
            "train_res": train_res,
            "benchmarks": benchmarks,
            "horizons": horizons,
            "frozen_kv": frozen_kv,
            "audit_wall_sec": audit_sec,
            "total_wall_sec": total_sec,
            "estimated_total_arm_usd": round(total_sec * H100_RATE_PER_SEC, 3),
        }
        res_dir = Path("/cache/results")
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / f"{arm}_rolesplit_s{seed}.json").write_text(json.dumps(result_obj, indent=2))
        data_vol.commit()
        return result_obj

    @app.local_entrypoint()
    def main(max_arm_seconds: float = 2400.0, force_retrain: bool = False) -> None:
        print(
            f"Launching 2 parallel H100 runs (resume_saved={not force_retrain}, full unprobed & frozen-clock 16k audit): {ROLESPLIT_ARMS}",
            flush=True,
        )
        new_runs: List[Dict[str, Any]] = []
        per_model: Dict[str, Any] = {}
        horizon_all: Dict[str, Dict[str, Any]] = {"T4096": {}, "T8192": {}, "T16384": {}}
        frozen_kv_all: Dict[str, Any] = {}
        spent = 0.0

        call_args = [(a, 0, max_arm_seconds, force_retrain) for a in ROLESPLIT_ARMS]
        for out in train_and_audit_rolesplit_arm.starmap(call_args):
            a = out["arm"]
            new_runs.append(out["train_res"])
            per_model[a] = out["benchmarks"]
            for tk, hv in out["horizons"].items():
                horizon_all[tk][a] = hv
            frozen_kv_all[a] = out["frozen_kv"]
            spent += out["estimated_total_arm_usd"]
            print(
                f"Finished {a}: FW5M={per_model[a]['fineweb_full_5M_nll']:.4f}, "
                f"WT103={per_model[a]['wikitext103_ppl']:.2f}, LAMBADA={per_model[a]['lambada_ppl']:.1f}, "
                f"PyPPL={per_model[a]['code_all_ppl']:.2f}, "
                f"Frozen16k={frozen_kv_all[a]['T16384_prose_overwritten_acc']:.3f}/{frozen_kv_all[a]['T16384_prose_untouched_acc']:.3f} "
                f"(${out['estimated_total_arm_usd']:.2f})",
                flush=True,
            )

        payload = {
            "estimated_total_usd": round(spent, 3),
            "new_500m_runs": new_runs,
            "per_model_benchmarks": per_model,
            "horizon_4k_8k_16k": horizon_all,
            "frozen_clock_kv_1k_4k_8k_16k": frozen_kv_all,
        }
        out_dir = _REPO_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        prior_path = out_dir / "decisive_closure_124m.json"
        prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
        out_json = out_dir / "rolesplit_closure_124m.json"
        out_md = out_dir / "rolesplit_closure_124m.md"
        out_json.write_text(json.dumps(payload, indent=2))
        md = format_rolesplit_closure_md(payload, prior_decisive=prior)
        out_md.write_text(md)
        print("\n" + md, flush=True)
        print(f"Saved -> {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()
    if args.local_smoke:
        run_local_smoke()
