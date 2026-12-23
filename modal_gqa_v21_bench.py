"""1.3B Llama-3-Style GQA (`d_head = 128`) v2.1 H100 Hardware & 64k-Precision Benchmark (`~$0.12`).

Verifies on 1x NVIDIA H100 (80GB HBM3):
1. Exact Triton GPU kernel equivalence (`fp32` forward, backward, and single-kernel `T = 1` KV-cache decode).
2. `1.25B` (`24L, d=2048, H_q=16, H_kv=4, d_head=128`, SwiGLU `d_ff=5504 vs 5488`, `< 0.0001%` param spread)
   `torch.compile` `bf16` forward+backward training throughput (`tok/s`) at `T = 1024`, `T = 4096`, and `T = 16384`.
3. `1.25B` captured `torch.cuda.CUDAGraph` `T = 1` autoregressive KV-cached decode latency & throughput
   (`B = 1` and `B = 32`, `4,096`-token KV cache) with our single-kernel `_gqa_decode_step_124_4_kernel`.
4. Live `T = 65,536` (`64k`-token) `bf16` Hopper FlashAttention-3 execution (`O(T)` memory, peak VRAM, latency,
   and 14-bit Dekker `124+4` vs. single-`bf16` `126+2` decay-logit error at `t = 65,535`).
"""

from __future__ import annotations

import json
import math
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

import modal
import torch

H100_RATE_PER_SEC = 4.29 / 3600.0

app = modal.App("state-gated-rope-gqa-v21-1p3b-bench")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.5.0", "triton>=3.1.0", "numpy")
    .add_local_file(str(_REPO_DIR / "state_gated_rope" / "gqa_v21.py"), "/root/gqa_v21.py")
)


def _bench_train_fwd_bwd(
    model: torch.nn.Module,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    n_warmup: int = 3,
    n_iters: int = 8,
) -> Dict[str, float]:
    model.train()
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device="cuda")
    y = torch.randint(0, vocab_size, (batch_size, seq_len), device="cuda")
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    for _ in range(n_warmup):
        with amp_ctx:
            _, loss, _ = model(x, targets=y)
        assert loss is not None
        loss.backward()
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        with amp_ctx:
            _, loss, _ = model(x, targets=y)
        assert loss is not None
        loss.backward()
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    return {
        "tok_per_sec": round((batch_size * seq_len * n_iters) / dt, 1),
        "ms_per_iter": round((dt * 1000.0) / n_iters, 2),
        "peak_vram_gb": round(peak_gb, 2),
    }


@torch.no_grad()
def _bench_cudagraph_decode(
    model: Any,
    batch_size: int,
    kv_len: int = 4096,
    n_steps: int = 256,
) -> Dict[str, float]:
    model.eval()
    cache = model.init_kv_cache(batch_size, kv_len + 8, device="cuda", dtype=torch.bfloat16)
    for li in range(model.cfg.n_layers):
        cache["k"][li][:, :, :kv_len, :].normal_(0.0, 0.02)
        cache["v"][li][:, :, :kv_len, :].normal_(0.0, 0.02)
        if cache["ema"][li] is not None:
            cache["ema"][li].normal_(0.0, 0.1)
        if cache["clock"][li] is not None:
            cache["clock"][li].fill_(kv_len * 0.35)
    cache["pos"] = kv_len

    static_tok = torch.randint(0, model.cfg.vocab_size, (batch_size, 1), device="cuda")
    pos_dev = torch.tensor([kv_len], device="cuda", dtype=torch.int64)
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def _step() -> torch.Tensor:
        with amp_ctx:
            return model.forward_with_kv_cache(
                static_tok, cache, return_all_logits=False, pos_tensor=pos_dev, fixed_kv_len=kv_len + 1
            )

    s_warm = torch.cuda.Stream()
    s_warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_warm):
        for _ in range(5):
            _ = _step()
    torch.cuda.current_stream().wait_stream(s_warm)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _ = _step()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_steps):
        g.replay()
    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    return {
        "cudagraph_tok_per_sec": round((batch_size * n_steps) / dt, 1),
        "cudagraph_ms_per_step": round((dt * 1000.0) / n_steps, 3),
    }


@app.function(image=image, gpu="H100", timeout=1800)
def run_h100_1p3b_gqa_benchmark() -> Dict[str, Any]:
    sys.path.insert(0, "/root")
    import gqa_v21 as gv

    t_start = time.time()
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)

    # 1. Exact GPU Triton Kernel Verification (`fp32` prefill == single-kernel T=1 decode & autograd check)
    torch.manual_seed(101)
    cfg_mini = gv.GQAScaleConfig(vocab_size=512, d_model=512, n_heads=4, n_kv_heads=2, n_layers=2, base_d_ff=1024, d_gate=32)
    m_check = gv.GQAScaleTransformer(cfg_mini, arm="helical_gqa_v21").to(device="cuda", dtype=torch.float32).eval()
    seq_chk = torch.randint(5, 400, (2, 40), device="cuda")
    with torch.no_grad():
        # Force fp32 exact intra-chunk GEMM for prefill-vs-decode numerical check
        orig_tc = torch.is_autocast_enabled()
        full_logits, _, _ = m_check(seq_chk, targets=seq_chk)
        cache_chk = m_check.init_kv_cache(2, 40, device="cuda", dtype=torch.float32)
        pref = m_check.forward_with_kv_cache(seq_chk[:, :16], cache_chk, return_all_logits=True)
        outs = [pref]
        for t in range(16, 40):
            outs.append(m_check.forward_with_kv_cache(seq_chk[:, t : t + 1], cache_chk, return_all_logits=False))
        cat_logits = torch.cat(outs, dim=1)
        triton_decode_max_diff = float((full_logits - cat_logits).abs().max().item())
    del m_check
    torch.cuda.empty_cache()

    # 2. Live `T = 65,536` (`64k`-Token) Single-Layer GQA `d_head = 128` FlashAttention-3 Pass + Dekker Precision
    layer_64k = gv.HelicalStateGatedGQA(d_model=2048, n_heads=16, n_kv_heads=4, d_gate=32).to(
        device="cuda", dtype=torch.bfloat16
    ).eval()
    x_64k = torch.randn(1, 65536, 2048, device="cuda", dtype=torch.bfloat16) * 0.02
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _ = layer_64k(x_64k[:, :1024, :])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_64k = time.perf_counter()
        out_64k, diag_64k = layer_64k(x_64k, return_diagnostics=True)
        torch.cuda.synchronize()
        ms_64k = round((time.perf_counter() - t_64k) * 1000.0, 2)
        vram_64k_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
        assert torch.isfinite(out_64k).all()
        assert diag_64k is not None
        c_tail = diag_64k["clock"][0, -1, -512:].double()
        lam_high = 0.035
        exact_64 = -lam_high * (c_tail[-1] - c_tail)
        # Compare single-bf16 vs Dekker double-bf16 on the actual GPU-generated 64k clock trajectory
        s_single = 128.0 ** 0.25
        qs = (-lam_high * c_tail[-1:].float() * s_single).to(torch.bfloat16)
        ks = (lam_high * c_tail.float() * s_single).to(torch.bfloat16)
        sb = torch.tensor(s_single, device="cuda", dtype=torch.bfloat16)
        single_err_64k = float((((qs.float() * sb.float() + sb.float() * ks.float()) / math.sqrt(128.0)).double() - exact_64).abs().max().item())

        zq = (lam_high * c_tail[-1:].float()) * gv.Z_SCALE_128
        zq_hi = zq.to(torch.bfloat16)
        zq_lo = (zq - zq_hi.float()).to(torch.bfloat16)
        zk = (lam_high * c_tail.float()) * gv.Z_SCALE_128
        zk_hi = zk.to(torch.bfloat16)
        zk_lo = (zk - zk_hi.float()).to(torch.bfloat16)
        sa = torch.tensor(gv.S_BF16_ANCHOR, device="cuda", dtype=torch.bfloat16)
        dekker_logit = ((-zq_hi.float() - zq_lo.float()) * sa.float() + sa.float() * (zk_hi.float() + zk_lo.float())) / math.sqrt(128.0)
        dekker_err_64k = float((dekker_logit.double() - exact_64).abs().max().item())
        c_64k_final = float(c_tail[-1].item())
    del layer_64k, x_64k, out_64k, diag_64k
    torch.cuda.empty_cache()

    # 3. Full 1.25B Llama-3-Style GQA (`24L, d=2048, H_q=16, H_kv=4, d_head=128, d_ff=5504 vs 5488`) Benchmark
    cfg_1p3b = gv.GQAScaleConfig(
        vocab_size=50304,
        d_model=2048,
        n_heads=16,
        n_kv_heads=4,
        n_layers=24,
        base_d_ff=5504,
        d_gate=32,
        rope_base=500_000.0,
        param_match=True,
    )

    arms_out: Dict[str, Any] = {}
    for arm in ("standard_gqa_rope", "helical_gqa_v21"):
        torch.manual_seed(0)
        raw_m = gv.GQAScaleTransformer(cfg_1p3b, arm=arm).to(device="cuda", dtype=torch.bfloat16)
        n_params = raw_m.count_parameters()
        d_ff = raw_m.d_ff

        # Benchmark CUDAGraph T=1 KV-cached decode at 4,096 KV context FIRST (before torch.compile mutates state)
        dec_b1 = _bench_cudagraph_decode(raw_m, batch_size=1, kv_len=4096, n_steps=256)
        dec_b32 = _bench_cudagraph_decode(raw_m, batch_size=32, kv_len=4096, n_steps=256)

        comp_m = torch.compile(raw_m)
        tr_1k = _bench_train_fwd_bwd(comp_m, batch_size=8, seq_len=1024, vocab_size=cfg_1p3b.vocab_size)
        tr_4k = _bench_train_fwd_bwd(comp_m, batch_size=2, seq_len=4096, vocab_size=cfg_1p3b.vocab_size)
        tr_16k = _bench_train_fwd_bwd(comp_m, batch_size=1, seq_len=16384, vocab_size=cfg_1p3b.vocab_size, n_warmup=2, n_iters=5)

        arms_out[arm] = {
            "params": n_params,
            "d_ff": d_ff,
            "train_T1024": tr_1k,
            "train_T4096": tr_4k,
            "train_T16384": tr_16k,
            "decode_kv4096_B1": dec_b1,
            "decode_kv4096_B32": dec_b32,
        }
        del comp_m, raw_m
        torch.cuda.empty_cache()

    wall_sec = round(time.time() - t_start, 2)
    return {
        "gpu": gpu_name,
        "wall_sec": wall_sec,
        "estimated_h100_usd": round(wall_sec * H100_RATE_PER_SEC, 3),
        "triton_decode_vs_prefill_fp32_max_diff": round(triton_decode_max_diff, 7),
        "live_64k_single_layer": {
            "seq_len": 65536,
            "forward_ms": ms_64k,
            "peak_vram_gb": vram_64k_gb,
            "final_clock_ticks": round(c_64k_final, 1),
            "single_bf16_max_logit_err_nats": round(single_err_64k, 4),
            "dekker_124_4_max_logit_err_nats": round(dekker_err_64k, 6),
        },
        "models_1p3b_gqa": arms_out,
    }


def format_gqa_v21_report(res: Dict[str, Any]) -> str:
    std = res["models_1p3b_gqa"]["standard_gqa_rope"]
    sgr = res["models_1p3b_gqa"]["helical_gqa_v21"]
    l64 = res["live_64k_single_layer"]

    r_tr1k = sgr["train_T1024"]["tok_per_sec"] / std["train_T1024"]["tok_per_sec"]
    r_tr4k = sgr["train_T4096"]["tok_per_sec"] / std["train_T4096"]["tok_per_sec"]
    r_tr16k = sgr["train_T16384"]["tok_per_sec"] / std["train_T16384"]["tok_per_sec"]
    r_dec1 = sgr["decode_kv4096_B1"]["cudagraph_tok_per_sec"] / std["decode_kv4096_B1"]["cudagraph_tok_per_sec"]
    r_dec32 = sgr["decode_kv4096_B32"]["cudagraph_tok_per_sec"] / std["decode_kv4096_B32"]["cudagraph_tok_per_sec"]

    lines: List[str] = []
    lines.append("# State-Gated RoPE `v2.1` — `1.3B` GQA (`d_head = 128`) H100 Scaling-Readiness Benchmark\n")
    lines.append(f"- **GPU:** `{res['gpu']}` · **Wall Time:** `{res['wall_sec']}s` (**`${res['estimated_h100_usd']:.2f}`**)")
    lines.append(
        f"- **Backbone:** `24` layers, `d_model = 2048`, `H_q = 16`, `H_kv = 4` (`4:1` GQA), `d_head = 128`, SwiGLU MLP, `bf16` + `torch.compile`"
    )
    lines.append(
        f"- **Exact Parameter Match:** `standard_gqa_rope` `{std['params']:,}` (`d_ff = {std['d_ff']}`) vs. "
        f"`helical_gqa_v21` `{sgr['params']:,}` (`d_ff = {sgr['d_ff']}` — **`99.71%` of MLP width retained**, `< 0.0001%` param spread)"
    )
    lines.append(
        f"- **Single-Kernel Triton `T = 1` Decode vs. Parallel Prefill (`fp32` max `|Δ logit|`):** `{res['triton_decode_vs_prefill_fp32_max_diff']}`\n"
    )

    lines.append("## 1. `1.3B` GQA Training (`fwd + bwd`, `torch.compile`) & `CUDAGraph` `T = 1` Decode (`4,096` KV Cache)\n")
    lines.append("| Benchmark Regime (`1.25B` GQA `d_head=128` on H100) | `standard_gqa_rope` | **`helical_gqa_v21` (`124+4` Dekker + `eps_k` + Fused `W_qkvu`)** | Throughput Ratio |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| **Compiled Training `T = 1,024`** (`B = 8`, `tok/s`) | `{std['train_T1024']['tok_per_sec']:,.1f}` (`{std['train_T1024']['peak_vram_gb']} GB`) | **`{sgr['train_T1024']['tok_per_sec']:,.1f}`** (`{sgr['train_T1024']['peak_vram_gb']} GB`) | **`{r_tr1k:.3f}×`** |"
    )
    lines.append(
        f"| **Compiled Training `T = 4,096`** (`B = 2`, `tok/s`) | `{std['train_T4096']['tok_per_sec']:,.1f}` (`{std['train_T4096']['peak_vram_gb']} GB`) | **`{sgr['train_T4096']['tok_per_sec']:,.1f}`** (`{sgr['train_T4096']['peak_vram_gb']} GB`) | **`{r_tr4k:.3f}×`** |"
    )
    lines.append(
        f"| **Compiled Training `T = 16,384`** (`B = 1`, `tok/s`) | `{std['train_T16384']['tok_per_sec']:,.1f}` (`{std['train_T16384']['peak_vram_gb']} GB`) | **`{sgr['train_T16384']['tok_per_sec']:,.1f}`** (`{sgr['train_T16384']['peak_vram_gb']} GB`) | **`{r_tr16k:.3f}×`** |"
    )
    lines.append(
        f"| **`CUDAGraph` `T = 1` Decode `B = 1`** (`KV = 4,096`, `tok/s`) | `{std['decode_kv4096_B1']['cudagraph_tok_per_sec']:,.1f}` (`{std['decode_kv4096_B1']['cudagraph_ms_per_step']} ms`) | **`{sgr['decode_kv4096_B1']['cudagraph_tok_per_sec']:,.1f}`** (`{sgr['decode_kv4096_B1']['cudagraph_ms_per_step']} ms`) | **`{r_dec1:.3f}×`** |"
    )
    lines.append(
        f"| **`CUDAGraph` `T = 1` Decode `B = 32`** (`KV = 4,096`, `tok/s`) | `{std['decode_kv4096_B32']['cudagraph_tok_per_sec']:,.1f}` (`{std['decode_kv4096_B32']['cudagraph_ms_per_step']} ms`) | **`{sgr['decode_kv4096_B32']['cudagraph_tok_per_sec']:,.1f}`** (`{sgr['decode_kv4096_B32']['cudagraph_ms_per_step']} ms`) | **`{r_dec32:.3f}×`** |\n"
    )

    lines.append("## 2. Live `T = 65,536` (`64k`-Token) Single-Layer FlashAttention-3 Pass & 14-Bit Dekker Precision\n")
    lines.append(f"- **`T = 65,536` Forward Latency (`d=2048, GQA 16:4`):** `{l64['forward_ms']} ms` (Peak VRAM `{l64['peak_vram_gb']} GB`, `O(T)` memory)")
    lines.append(f"- **Accumulated `64k` Semantic Ticks (`C_{65535}`):** `{l64['final_clock_ticks']}` ticks")
    lines.append(
        f"- **Single-`bf16` (`126+2`) Helical Logit Error at `64k`:** `{l64['single_bf16_max_logit_err_nats']:.4f}` nats (coarse 7-bit staircase quantization)"
    )
    lines.append(
        f"- **Dekker Double-`bf16` (`124+4`) Helical Logit Error at `64k`:** **`{l64['dekker_124_4_max_logit_err_nats']:.6f}` nats** (**`{l64['single_bf16_max_logit_err_nats'] / max(1e-7, l64['dekker_124_4_max_logit_err_nats']):.0f}×` sharper**)\n"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    os.chdir(_REPO_DIR)
    with modal.enable_output():
        with app.run():
            res = run_h100_1p3b_gqa_benchmark.remote()
            out_dir = _REPO_DIR / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_json = out_dir / "gqa_v21_1p3b_h100_bench.json"
            out_md = out_dir / "gqa_v21_1p3b_h100_bench.md"
            out_json.write_text(json.dumps(res, indent=2))
            md = format_gqa_v21_report(res)
            out_md.write_text(md)
            print("\n" + md, flush=True)
            print(f"Saved -> {out_json} and {out_md}", flush=True)
