"""Multi-GPU (`torchrun` DDP) 350M & 1.2B GQA Chinchilla Pretraining & Zero-Shot 64k RULER Eval Runner.

Ready-to-launch single-node / multi-GPU (`1x8 H100` DDP) and single-GPU / CPU-smoke training & evaluation
harness implementing `SCALING_PLAN_350M_1P3B.md`:

- **TensorCore-Aligned Parameter-Matched GQA Models (`state_gated_rope/gqa_v21.py`):**
  - `stage1_350m`: `24L, d=1024, H_q=8, H_kv=4, d_head=128`, 16-aligned per-layer `d_ff` (`~334.68M` params)
  - `stage2_1p3b`: `24L, d=2048, H_q=16, H_kv=4, d_head=128`, 16-aligned per-layer `d_ff` (`~1,166.38M` params)
  - `mini_smoke`: tiny `4L, d=256->512 (d_head=128)` config for instant local CPU / CI verification
- **Deterministic Non-Overlapping `85% FineWeb-Edu + 15% Code` Memmap Shard Builder & Streamer:**
  Sequential rank-sharded cursor `[step * B_global * T : (step + 1) * B_global * T]` with zero token repetition
  and pinned-memory async CUDA double-buffering (`PinnedDoubleBufferLoader`).
- **Atomic Step-Resumable Checkpointing:**
  Persists pure unprobed model weights, optimizer state, exact token cursor, and RNG states for preemptible nodes.
- **Zero-Shot `4k -> 64k` RULER-Style & Extrapolation Evaluation Suite:**
  1. Multi-Key Needle-in-a-Haystack (`multikey_niah`) across document depths `0%..100%`
  2. Multi-Hop Variable Tracking & State Overwrite (`ruler_variable_tracking`: overwritten latest value + untouched
     early variable retention under 100%-frozen-clock readout probing)
  3. Unprobed per-quarter language-modeling cross-entropy `Q1..Q4` across `4k..64k`
  4. 24-layer GQA role-split clock hierarchy diagnostics (`hk=0` vault vs. `hk=H_kv-1` syntactic ruler).

Usage (`1x8 H100` node):
  # 1. Build mixed 85% FineWeb-Edu + 15% Python binary shards once
  #    (Requires HF_TOKEN with BigCode StarCoder terms accepted; pass --target-train-tokens 29000000000 for stage2_1p3b)
  python3 train_gqa_scale.py --prepare-data --data-dir /data/sgr_mix --target-train-tokens 8500000000

  # 2. Launch Stage-1 350M arm (8.0B tokens, T=4096) across 8x H100
  torchrun --standalone --nproc_per_node=8 train_gqa_scale.py \\
      --preset stage1_350m --arm helical_gqa_v21 --data-dir /data/sgr_mix \\
      --out-dir /checkpoints/stage1_350m_helical --eval-ruler
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.optimizer import register_optimizer_step_post_hook

from state_gated_rope.gqa_v21 import (
    GQAScaleConfig,
    GQAScaleTransformer,
    HelicalStateGatedGQA,
)

VALID_GQA_ARMS = (
    "standard_gqa_rope",
    "irope_3to1_gqa",
    "helical_gqa_v21",
    "split_ema2_linear_gqa",
    "linear_gqa_v21",
    "fox_dekker_gqa",
)


@dataclass
class TrainRunPreset:
    name: str
    model_cfg: GQAScaleConfig
    seq_len: int
    global_batch_seqs: int
    micro_batch_seqs: int
    total_tokens: int
    peak_lr: float
    min_lr: float
    warmup_steps: int
    weight_decay: float = 0.1
    grad_clip: float = 1.0


def get_preset(name: str, total_tokens_override: Optional[int] = None) -> TrainRunPreset:
    if name == "stage1_350m":
        toks = total_tokens_override or 8_000_000_000
        return TrainRunPreset(
            name=name,
            model_cfg=GQAScaleConfig(
                vocab_size=50304,
                d_model=1024,
                n_heads=8,
                n_kv_heads=4,
                n_layers=24,
                base_d_ff=2816,
                d_gate=32,
                rope_base=500_000.0,
                param_match=True,
            ),
            seq_len=4096,
            global_batch_seqs=128,  # 524,288 tok/step
            micro_batch_seqs=4,     # 4 seqs/GPU x 8 GPUs x 4 accum = 128
            total_tokens=toks,
            peak_lr=4.0e-4,
            min_lr=4.0e-5,
            warmup_steps=400,
        )
    if name == "stage1_350m_isoflop_6p2b":
        toks = total_tokens_override or 6_200_000_000
        return replace(get_preset("stage1_350m", total_tokens_override=toks), name=name)
    if name == "stage2_1p3b":
        toks = total_tokens_override or 28_000_000_000
        return TrainRunPreset(
            name=name,
            model_cfg=GQAScaleConfig(
                vocab_size=50304,
                d_model=2048,
                n_heads=16,
                n_kv_heads=4,
                n_layers=24,
                base_d_ff=5504,
                d_gate=32,
                rope_base=500_000.0,
                param_match=True,
            ),
            seq_len=4096,
            global_batch_seqs=256,  # 1,048,576 tok/step
            micro_batch_seqs=2,     # 2 seqs/GPU x 8 GPUs x 16 accum = 256
            total_tokens=toks,
            peak_lr=3.0e-4,
            min_lr=3.0e-5,
            warmup_steps=500,
        )
    if name == "mini_smoke":
        toks = total_tokens_override or 4096
        return TrainRunPreset(
            name=name,
            model_cfg=GQAScaleConfig(
                vocab_size=256,
                d_model=512,
                n_heads=4,
                n_kv_heads=2,
                n_layers=4,
                base_d_ff=512,
                d_gate=16,
                rope_base=10_000.0,
                param_match=True,
            ),
            seq_len=64,
            global_batch_seqs=4,
            micro_batch_seqs=2,
            total_tokens=toks,
            peak_lr=1.0e-3,
            min_lr=1.0e-4,
            warmup_steps=2,
        )
    raise ValueError(f"Unknown preset {name!r}")


# ---------------------------------------------------------------------------
# 1. Deterministic Non-Overlapping Sequential Data Streamer & Double Buffer
# ---------------------------------------------------------------------------


class SequentialShardedTokenDataset:
    """Epoch-free sequential non-overlapping token slicer across DDP ranks."""

    def __init__(self, bin_path: Path | np.ndarray, seq_len: int) -> None:
        if isinstance(bin_path, np.ndarray):
            self.tokens = bin_path
        else:
            self.tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.total_available = len(self.tokens) - 1

    def fetch_microbatch_numpy(
        self,
        global_step: int,
        global_batch_seqs: int,
        rank: int,
        world_size: int,
        accum_idx: int,
        micro_batch_seqs: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return strictly disjoint `(x, y)` int64 arrays of shape `(micro_batch_seqs, seq_len)`."""
        seqs_per_rank = global_batch_seqs // world_size
        base_seq_idx = global_step * global_batch_seqs + rank * seqs_per_rank + accum_idx * micro_batch_seqs
        T = self.seq_len
        xs = np.empty((micro_batch_seqs, T), dtype=np.int64)
        ys = np.empty((micro_batch_seqs, T), dtype=np.int64)
        max_valid_start = max(1, self.total_available - T + 1)
        for bi in range(micro_batch_seqs):
            start = ((base_seq_idx + bi) * T) % max_valid_start
            chunk = self.tokens[start : start + T + 1]
            xs[bi] = chunk[:-1]
            ys[bi] = chunk[1:]
        return xs, ys


class PinnedDoubleBufferLoader:
    """Overlaps pageable memmap->pinned host copies with async H2D DMA transfers on CUDA."""

    def __init__(
        self,
        dataset: SequentialShardedTokenDataset,
        global_batch_seqs: int,
        micro_batch_seqs: int,
        rank: int,
        world_size: int,
        device: torch.device,
    ) -> None:
        if global_batch_seqs % (world_size * micro_batch_seqs) != 0:
            raise ValueError(
                f"global_batch_seqs={global_batch_seqs} must be divisible by world_size*micro_batch_seqs="
                f"{world_size * micro_batch_seqs}"
            )
        self.dataset = dataset
        self.global_batch_seqs = global_batch_seqs
        self.micro_batch_seqs = micro_batch_seqs
        self.grad_accum = global_batch_seqs // (world_size * micro_batch_seqs)
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.use_cuda_pin = device.type == "cuda"
        T = dataset.seq_len
        if self.use_cuda_pin:
            self._pin_x = [torch.empty((micro_batch_seqs, T), dtype=torch.long, pin_memory=True) for _ in range(2)]
            self._pin_y = [torch.empty((micro_batch_seqs, T), dtype=torch.long, pin_memory=True) for _ in range(2)]
            self._copy_stream: Optional[torch.cuda.Stream] = torch.cuda.Stream(device=device)
            self._slot_events: List[torch.cuda.Event] = [torch.cuda.Event() for _ in range(2)]
        else:
            self._pin_x = []
            self._pin_y = []
            self._copy_stream = None
            self._slot_events = []

    def get_batch(self, global_step: int, accum_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = self.dataset.fetch_microbatch_numpy(
            global_step=global_step,
            global_batch_seqs=self.global_batch_seqs,
            rank=self.rank,
            world_size=self.world_size,
            accum_idx=accum_idx,
            micro_batch_seqs=self.micro_batch_seqs,
        )
        if not self.use_cuda_pin:
            return torch.from_numpy(xs).to(self.device), torch.from_numpy(ys).to(self.device)
        slot = accum_idx % 2
        # Wait for any prior async H2D DMA reading this pinned host slot before overwriting it on CPU
        self._slot_events[slot].synchronize()
        self._pin_x[slot].copy_(torch.from_numpy(xs))
        self._pin_y[slot].copy_(torch.from_numpy(ys))
        assert self._copy_stream is not None
        with torch.cuda.stream(self._copy_stream):
            gx = self._pin_x[slot].to(self.device, non_blocking=True)
            gy = self._pin_y[slot].to(self.device, non_blocking=True)
            self._slot_events[slot].record(self._copy_stream)
        torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
        return gx, gy


def build_mixed_pretrain_shards(
    out_dir: Path,
    target_train_tokens: int = 8_500_000_000,
    val_prose_tokens: int = 10_000_000,
    val_code_tokens: int = 5_000_000,
    code_ratio: float = 0.15,
) -> Dict[str, Any]:
    """Stream deterministic 85% FineWeb-Edu + 15% Python code into uint16 GPT-2 BPE binary shards."""
    import tiktoken
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    prose_stream = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-100BT", split="train", streaming=True))
    code_stream = iter(load_dataset("bigcode/starcoderdata", data_dir="python", split="train", streaming=True))

    def _fill_shard(path: Path, n_toks: int, stream_it: Any, text_keys: Tuple[str, ...]) -> int:
        tmp_path = path.with_name(path.name + ".tmp")
        mm: Optional[np.memmap] = None
        written = 0
        try:
            mm = np.memmap(tmp_path, dtype=np.uint16, mode="w+", shape=(n_toks,))
            while written < n_toks:
                row = next(stream_it)
                txt = next((row[k] for k in text_keys if k in row and row[k]), "")
                if not txt:
                    continue
                ids = enc.encode_ordinary(txt)
                ids.append(eot)
                take = min(len(ids), n_toks - written)
                mm[written : written + take] = np.asarray(ids[:take], dtype=np.uint16)
                written += take
            mm.flush()
            mm = None
            os.replace(tmp_path, path)
            return written
        except BaseException:
            mm = None
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    # Strictly disjoint validation shards consumed BEFORE any training document
    _fill_shard(out_dir / "val_prose.bin", val_prose_tokens, prose_stream, ("text",))
    _fill_shard(out_dir / "val_code.bin", val_code_tokens, code_stream, ("content", "text", "output"))

    # Interleaved 85% prose / 15% code deterministic block packing (17 prose docs : 3 code docs)
    train_path = out_dir / "train_mixed.bin"
    train_tmp = out_dir / "train_mixed.bin.tmp"
    train_mm: Optional[np.memmap] = None
    written = 0
    prose_written = 0
    code_written = 0
    try:
        train_mm = np.memmap(train_tmp, dtype=np.uint16, mode="w+", shape=(target_train_tokens,))
        while written < target_train_tokens:
            want_code = (code_written / max(1, written)) < code_ratio and written > 0
            try:
                row = next(code_stream if want_code else prose_stream)
            except StopIteration as exc:
                which = "bigcode/starcoderdata (python)" if want_code else "HuggingFaceFW/fineweb-edu"
                raise RuntimeError(
                    f"Stream {which} exhausted after {written:,}/{target_train_tokens:,} tokens "
                    f"(prose={prose_written:,}, code={code_written:,})."
                ) from exc
            keys = ("content", "text", "output") if want_code else ("text",)
            txt = next((row[k] for k in keys if k in row and row[k]), "")
            if not txt:
                continue
            ids = enc.encode_ordinary(txt)
            ids.append(eot)
            take = min(len(ids), target_train_tokens - written)
            train_mm[written : written + take] = np.asarray(ids[:take], dtype=np.uint16)
            written += take
            if want_code:
                code_written += take
            else:
                prose_written += take
        train_mm.flush()
        train_mm = None
        os.replace(train_tmp, train_path)
    except BaseException:
        train_mm = None
        if train_tmp.exists():
            train_tmp.unlink()
        raise
    meta = {
        "train_tokens": int(written),
        "prose_tokens": int(prose_written),
        "code_tokens": int(code_written),
        "realized_code_ratio": round(code_written / max(1, written), 4),
        "val_prose_tokens": val_prose_tokens,
        "val_code_tokens": val_code_tokens,
        "eot_token": int(eot),
    }
    meta_tmp = out_dir / "shard_meta.json.tmp"
    try:
        meta_tmp.write_text(json.dumps(meta, indent=2))
        os.replace(meta_tmp, out_dir / "shard_meta.json")
    except BaseException:
        if meta_tmp.exists():
            meta_tmp.unlink()
        raise
    return meta


# ---------------------------------------------------------------------------
# 2. Cosine Schedule, Optimizer & Atomic Resumable Checkpoints
# ---------------------------------------------------------------------------


def cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def build_optimizer(model: nn.Module, lr: float, weight_decay: float, is_cuda: bool) -> torch.optim.AdamW:
    decay_params: List[nn.Parameter] = []
    nodecay_params: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and not any(k in name for k in ("tok_emb", "lm_head", "norm")):
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=is_cuda,
    )


def save_atomic_checkpoint(
    ckpt_path: Path,
    raw_model: GQAScaleTransformer,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    preset: TrainRunPreset,
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".tmp")
    payload = {
        "arm": raw_model.arm,
        "cfg": asdict(raw_model.cfg),
        "layer_dffs": raw_model.layer_dffs,
        "step": step,
        "tokens_seen": tokens_seen,
        "preset": preset.name,
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)


def load_checkpoint_if_exists(
    ckpt_path: Path,
    raw_model: GQAScaleTransformer,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[int, int]:
    if not ckpt_path.exists():
        return 0, 0
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_model.load_state_dict(payload["model_state_dict"], strict=True)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if "torch_rng_state" in payload:
        torch.set_rng_state(payload["torch_rng_state"])
    return int(payload["step"]), int(payload["tokens_seen"])


# ---------------------------------------------------------------------------
# 3. Zero-Shot Long-Context RULER (`4k -> 64k`) & Role-Split Clock Audit
# ---------------------------------------------------------------------------


GQA_CLOCK_PARAM_NAMES = ("gamma_logit", "alpha", "eps_logit", "gate_bias", "spiral_eta")

# Verified single-token GPT-2 BPE IDs (< 50,256; strictly excludes <|endoftext|> 50256 and padding rows 50257..50303):
# Variables: " alpha", " beta", " gamma", " delta", " lambda", " omega", " pi", " vector"
GPT2_RULER_VAR_TOKENS: Tuple[int, ...] = (17130, 12159, 34236, 25979, 37456, 37615, 31028, 15879)
# Values: " red", " blue", " green", " gold", " silver", " bronze", " north", " south", " east", " west", " iron", " copper"
GPT2_RULER_VAL_TOKENS: Tuple[int, ...] = (2266, 4171, 4077, 3869, 8465, 22101, 5093, 5366, 7627, 7421, 6953, 15317)
GPT2_RULER_CUE_ASSIGN: int = 796   # " ="
GPT2_RULER_CUE_QUERY: int = 198    # "\n"


def resolve_ruler_token_pools(vocab_size: int) -> Tuple[List[int], List[int], int, int]:
    """Return strictly in-vocabulary `(var_tokens, val_tokens, cue_assign, cue_query)` avoiding BPE padding slots."""
    if vocab_size >= 50257:
        return (
            list(GPT2_RULER_VAR_TOKENS),
            list(GPT2_RULER_VAL_TOKENS),
            GPT2_RULER_CUE_ASSIGN,
            GPT2_RULER_CUE_QUERY,
        )
    if vocab_size < 32:
        raise ValueError(f"vocab_size={vocab_size} too small for RULER variable tracking (need >= 32)")
    top = min(vocab_size, 50200)
    var_toks = list(range(max(4, top - 28), max(12, top - 20)))[:8]
    val_toks = list(range(max(12, top - 20), max(24, top - 8)))[:12]
    cue_assign = max(2, top - 4)
    cue_query = max(3, top - 3)
    return var_toks, val_toks, cue_assign, cue_query


def freeze_gqa_clock_parameters(model: GQAScaleTransformer) -> Dict[str, int]:
    """Freeze 100% of clock/floor/helical parameters with bitwise 0.0 drift even under decoupled AdamW weight decay."""
    frozen = 0
    trainable = 0
    for name, p in model.named_parameters():
        if any(k in name for k in GQA_CLOCK_PARAM_NAMES):
            p.requires_grad_(False)
            frozen += p.numel()
        else:
            p.requires_grad_(True)
            trainable += p.numel()

    # Zero gradients AND restore frozen `u_dim` rows inside fused `W_qkvu` after every optimizer step
    # (preventing decoupled AdamW weight decay `-lr * wd * w` from shrinking `u_proj` rows).
    frozen_slices: List[Tuple[nn.Parameter, int, torch.Tensor]] = []
    for blk in model.blocks:
        if isinstance(blk.attn, HelicalStateGatedGQA):
            qkv_dim = blk.attn.qkv_dim
            u_dim = blk.attn.u_dim
            frozen += u_dim * blk.attn.d_model
            trainable -= u_dim * blk.attn.d_model
            u_snap = blk.attn.qkvu.weight.detach()[qkv_dim:, :].clone()
            frozen_slices.append((blk.attn.qkvu.weight, qkv_dim, u_snap))

            def _zero_u_rows(grad: torch.Tensor, qd: int = qkv_dim) -> torch.Tensor:
                g = grad.clone()
                g[qd:, :] = 0.0
                return g

            blk.attn.qkvu.weight.register_hook(_zero_u_rows)

            def _restore_pre_fwd(mod: nn.Module, _inp: Any, qd: int = qkv_dim, snap: torch.Tensor = u_snap) -> None:
                with torch.no_grad():
                    mod.qkvu.weight.data[qd:, :].copy_(snap.to(device=mod.qkvu.weight.device, dtype=mod.qkvu.weight.dtype))

            blk.attn.register_forward_pre_hook(_restore_pre_fwd)

    if frozen_slices:
        param_ids = {id(w) for w, _, _ in frozen_slices}

        def _post_step_hook(opt: torch.optim.Optimizer, _args: Any, _kwargs: Any) -> None:
            opt_pids = {id(p) for pg in opt.param_groups for p in pg["params"]}
            if not (param_ids & opt_pids):
                return
            with torch.no_grad():
                for w, qd, snap in frozen_slices:
                    if id(w) in opt_pids:
                        w.data[qd:, :].copy_(snap.to(device=w.device, dtype=w.dtype))

        model._frozen_clock_opt_hook = register_optimizer_step_post_hook(_post_step_hook)  # type: ignore[attr-defined]

    return {"frozen_clock_params": frozen, "trainable_backbone_params": trainable}


def build_ruler_variable_tracking_batch(
    filler_tokens: np.ndarray,
    var_tokens: Sequence[int],
    val_tokens: Sequence[int],
    cue_assign: int,
    cue_query: int,
    batch_size: int,
    seq_len: int,
    n_vars: int = 8,
    n_hops_or_overwrites: int = 12,
    query_mode: str = "overwritten",
    needle_depth_frac: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct RULER-style multi-key NIAH / multi-hop variable reassignment & untouched retention sequences.

    Returns `(x, target_val, stale_first_val)` where:
      - `query_mode == "niah"`: places key-value needles around `needle_depth_frac` (`0.1 .. 0.9`)
      - `query_mode == "overwritten"`: initial bindings in first 12% of context, `n_hops_or_overwrites` updates
        across remaining context; queries an updated variable (tracks both latest accuracy and stale-first error)
      - `query_mode == "untouched"`: queries one of the early variables written in the first 12% of context that
        was NEVER overwritten across the entire `seq_len` (`4k..64k`) distractor stream.
    """
    gen = rng if rng is not None else np.random.default_rng(0)
    assert len(var_tokens) >= n_vars and len(val_tokens) >= 8
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    targets = np.empty((batch_size,), dtype=np.int64)
    stales = np.empty((batch_size,), dtype=np.int64)
    max_f = max(1, len(filler_tokens) - seq_len - 4)

    for b in range(batch_size):
        f_start = int(gen.integers(0, max_f))
        row = np.asarray(filler_tokens[f_start : f_start + seq_len], dtype=np.int64).copy()
        chosen_vars = gen.choice(var_tokens, size=n_vars, replace=False)
        init_vals = gen.choice(val_tokens, size=n_vars, replace=True)
        latest_vals = init_vals.copy()

        if query_mode == "niah":
            frac = 0.5 if needle_depth_frac is None else float(np.clip(needle_depth_frac, 0.05, 0.90))
            anchor = max(2, min(seq_len - 4 * n_vars - 5, int(frac * (seq_len - 5))))
            for i in range(n_vars):
                pos = anchor + 4 * i
                row[pos] = cue_query
                row[pos + 1] = chosen_vars[i]
                row[pos + 2] = cue_assign
                row[pos + 3] = init_vals[i]
            q_idx = int(gen.integers(0, n_vars))
            row[-3] = cue_query
            row[-2] = chosen_vars[q_idx]
            row[-1] = cue_assign
            targets[b] = init_vals[q_idx]
            stales[b] = init_vals[(q_idx + 1) % n_vars]
            xs[b] = row
            continue

        # Place initial bindings near beginning of sequence (first ~12% of context; 4-token `[cue_query, var, cue_assign, val]`)
        early_cap = seq_len // 2 if seq_len < 256 else seq_len // 8
        early_span = max(4 * n_vars, min(early_cap, 512))
        early_step = max(4, early_span // n_vars)
        for i in range(n_vars):
            pos = min(seq_len - 12, i * early_step)
            row[pos] = cue_query
            row[pos + 1] = chosen_vars[i]
            row[pos + 2] = cue_assign
            row[pos + 3] = init_vals[i]

        n_overwritten_pool = max(1, n_vars // 2)
        over_indices = list(range(n_overwritten_pool))
        untouched_indices = list(range(n_overwritten_pool, n_vars))

        mid_start = min(seq_len - 8, n_vars * early_step + 1)
        mid_end = max(mid_start, seq_len - 3)
        avail = max(0, (mid_end - mid_start) // 4)
        eff_updates = min(n_hops_or_overwrites, avail)
        if eff_updates > 0:
            slot_indices = np.round(np.linspace(0, avail - 1, num=eff_updates)).astype(np.int64)
            slots = mid_start + 4 * slot_indices
            for u_i, pos in enumerate(slots):
                vi = over_indices[u_i % len(over_indices)]
                # Exclude both latest AND initial value so final overwritten targets never silently equal init_vals[vi]
                cand_vals = [v for v in val_tokens if v != latest_vals[vi] and v != init_vals[vi]]
                if not cand_vals:
                    cand_vals = [v for v in val_tokens if v != latest_vals[vi]]
                new_v = int(gen.choice(cand_vals))
                latest_vals[vi] = new_v
                row[pos] = cue_query
                row[pos + 1] = chosen_vars[vi]
                row[pos + 2] = cue_assign
                row[pos + 3] = new_v

        if query_mode == "overwritten":
            q_idx = int(gen.choice(over_indices))
        else:
            q_idx = int(gen.choice(untouched_indices))
        row[-3] = cue_query
        row[-2] = chosen_vars[q_idx]
        row[-1] = cue_assign
        targets[b] = latest_vals[q_idx]
        stales[b] = init_vals[q_idx]
        xs[b] = row

    return (
        torch.from_numpy(xs).to(device),
        torch.from_numpy(targets).to(device),
        torch.from_numpy(stales).to(device),
    )


@torch.no_grad()
def evaluate_gqa_ruler_and_clocks(
    model: GQAScaleTransformer,
    val_tokens: np.ndarray,
    seq_lengths: Sequence[int] = (4096, 16384, 32768, 65536),
    n_eval: int = 64,
    batch_size: int = 4,
    device: torch.device | str = "cpu",
    evaluate_q_nll: bool = True,
) -> Dict[str, Any]:
    """Evaluate zero-shot RULER NIAH, Variable Tracking (overwritten + untouched), Q1..Q4 NLL, and 24L clock health."""
    model.eval()
    dev = torch.device(device)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    var_toks, val_toks, cue_assign, cue_query = resolve_ruler_token_pools(model.cfg.vocab_size)

    results: Dict[str, Any] = {"horizons": {}, "clock_hierarchy": []}
    for T in seq_lengths:
        if len(val_tokens) <= T + 4:
            continue
        eff_bs = max(1, min(batch_size, 65536 // max(1, T)))
        n_batches = max(1, n_eval // eff_bs)
        rng = np.random.default_rng(2026 + T)

        h_metrics: Dict[str, float] = {}
        for mode in ("niah", "overwritten", "untouched"):
            hit = 0
            stale_hit = 0
            tot = 0
            for bi in range(n_batches):
                depth = ((bi % 5) + 0.5) / 5.0 if mode == "niah" else None
                x, y, y_stale = build_ruler_variable_tracking_batch(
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
                    device=dev,
                )
                with amp_ctx:
                    logits, _, _ = model(x)  # (B, 1, V) last-token inference fast path
                # Restrict argmax over candidate value pool (exact 1/12 = 8.33% uniform chance)
                pool_t = torch.tensor(val_toks, device=dev, dtype=torch.long)
                pool_logits = logits[:, 0, :].index_select(-1, pool_t)
                preds = pool_t[pool_logits.argmax(dim=-1)]
                hit += int((preds == y).sum().item())
                if mode == "overwritten":
                    stale_hit += int(((preds != y) & (preds == y_stale)).sum().item())
                tot += int(y.numel())
            h_metrics[f"{mode}_acc"] = round(hit / max(1, tot), 4)
            if mode == "overwritten":
                h_metrics["overwritten_stale_err"] = round(stale_hit / max(1, tot), 4)

        # Unprobed per-quarter language modeling NLL Q1..Q4 (chunked lm_head avoids 33 GB fp32 logits at T=64k)
        if evaluate_q_nll:
            q_sums = np.zeros(4, dtype=np.float64)
            q_cnts = np.zeros(4, dtype=np.int64)
            q_len = max(1, T // 4)
            max_chunks = min(max(1, n_eval // 2), (len(val_tokens) - 1) // T)
            ce_chunk_T = 4096
            for ci in range(0, max_chunks, eff_bs):
                ce = min(max_chunks, ci + eff_bs)
                xs = np.stack([val_tokens[c * T : (c + 1) * T] for c in range(ci, ce)]).astype(np.int64)
                ys = np.stack([val_tokens[c * T + 1 : (c + 1) * T + 1] for c in range(ci, ce)]).astype(np.int64)
                xt = torch.from_numpy(xs).to(dev)
                yt = torch.from_numpy(ys).to(dev)
                with amp_ctx:
                    h = model.tok_emb(xt)
                    for blk in model.blocks:
                        h, _ = blk(h, return_diagnostics=False)
                    h = model.final_norm(h)
                    tok_nll_parts: List[torch.Tensor] = []
                    for t0 in range(0, T, ce_chunk_T):
                        t1 = min(T, t0 + ce_chunk_T)
                        lg_c = model.lm_head(h[:, t0:t1, :])
                        y_c = yt[:, t0:t1]
                        tok_nll_parts.append(
                            F.cross_entropy(
                                lg_c.float().reshape(-1, lg_c.size(-1)),
                                y_c.reshape(-1),
                                reduction="none",
                            ).view(ce - ci, t1 - t0)
                        )
                    tok_nll = torch.cat(tok_nll_parts, dim=1)
                for qi in range(4):
                    s0 = qi * q_len
                    s1 = T if qi == 3 else (qi + 1) * q_len
                    sl = tok_nll[:, s0:s1]
                    q_sums[qi] += float(sl.sum().item())
                    q_cnts[qi] += int(sl.numel())
            h_metrics["quarter_nll_nats"] = [round(float(q_sums[i] / max(1, q_cnts[i])), 4) for i in range(4)]
        results["horizons"][f"T{T}"] = h_metrics

    # Role-split GQA clock hierarchy diagnostics on 1 batch
    diag_T = min(seq_lengths[0], len(val_tokens) - 2)
    if diag_T >= 16:
        xd = torch.from_numpy(np.asarray(val_tokens[:diag_T], dtype=np.int64)).unsqueeze(0).to(dev)
        with amp_ctx:
            _, _, diags = model(xd, return_diagnostics=True)
        if diags:
            for li, d in enumerate(diags):
                if d is None or "g" not in d:
                    continue
                g = d["g"][0].float()  # (H_kv, T)
                results["clock_hierarchy"].append(
                    {
                        "layer": li,
                        "group_mean_g": [round(float(g[hk].mean().item()), 4) for hk in range(g.shape[0])],
                        "group_std_g": [round(float(g[hk].std().item()), 4) for hk in range(g.shape[0])],
                        "eps": [round(float(e), 4) for e in d["eps"].float().tolist()],
                    }
                )
    return results


def run_frozen_clock_gqa_ruler_probe(
    raw_model: GQAScaleTransformer,
    train_filler_tokens: np.ndarray,
    val_tokens: np.ndarray,
    probe_seq_len: int,
    seq_lengths: Sequence[int] = (4096, 16384, 32768, 65536),
    probe_steps: int = 400,
    probe_batch_size: int = 8,
    probe_lr: float = 5.0e-5,
    lm_anchor_weight: float = 0.5,
    n_eval: int = 64,
    eval_batch_size: int = 4,
    device: torch.device | str = "cpu",
) -> Dict[str, Any]:
    """Run short-context (`probe_seq_len <= T_train`) 100%-frozen-clock readout format probe and evaluate 4k..64k RULER.

    Clones `raw_model` so the saved unprobed checkpoint is never mutated, freezes 100% of clock/floor/helical
    parameters (including `u_dim` rows inside fused `W_qkvu`), adapts readout formatting strictly at short
    `probe_seq_len` with a `0.5 * loss_lm` prose anchor (matching the 124M protocol), verifies bitwise `0.0`
    drift on every clock parameter, logs upstream clock-activation drift `mean(|g_after - g_before|)`, and
    evaluates across `seq_lengths`.
    """
    dev = torch.device(device)
    probe_model = copy.deepcopy(raw_model).to(dev)
    freeze_info = freeze_gqa_clock_parameters(probe_model)
    opt: Optional[torch.optim.Optimizer] = None
    try:
        clock_snaps: Dict[str, torch.Tensor] = {}
        for name, p in probe_model.named_parameters():
            if any(k in name for k in GQA_CLOCK_PARAM_NAMES):
                clock_snaps[name] = p.detach().clone()
        u_snaps: List[torch.Tensor] = [
            blk.attn.qkvu.weight.detach()[blk.attn.qkv_dim :, :].clone()
            for blk in probe_model.blocks
            if isinstance(blk.attn, HelicalStateGatedGQA)
        ]

        var_toks, val_toks, cue_assign, cue_query = resolve_ruler_token_pools(probe_model.cfg.vocab_size)
        eff_probe_T = max(64, min(int(probe_seq_len), 1024, max(64, len(train_filler_tokens) - 8)))
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

        # Measure pre-probe clock activations on a fixed held-out validation window to quantify upstream steering drift
        diag_T = min(int(seq_lengths[0]), len(val_tokens) - 2)
        g_before: List[torch.Tensor] = []
        if diag_T >= 16:
            xd_probe = torch.from_numpy(np.asarray(val_tokens[:diag_T], dtype=np.int64)).unsqueeze(0).to(dev)
            probe_model.eval()
            with torch.no_grad(), amp_ctx:
                _, _, pre_diags = probe_model(xd_probe, return_diagnostics=True)
            if pre_diags:
                g_before = [d["g"].float().cpu() for d in pre_diags if d is not None and "g" in d]

        opt = build_optimizer(probe_model, lr=probe_lr, weight_decay=0.01, is_cuda=(dev.type == "cuda"))
        rng = np.random.default_rng(202612)
        modes = ("niah", "overwritten", "untouched")
        max_lm_start = max(1, len(train_filler_tokens) - eff_probe_T - 2)
        lm_bs = max(1, min(probe_batch_size, 4))
        probe_model.train()

        for step_i in range(probe_steps):
            opt.zero_grad(set_to_none=True)
            mode = modes[step_i % 3]
            depth = float(rng.uniform(0.1, 0.85)) if mode == "niah" else None
            xb, yb, _ = build_ruler_variable_tracking_batch(
                filler_tokens=train_filler_tokens,
                var_tokens=var_toks,
                val_tokens=val_toks,
                cue_assign=cue_assign,
                cue_query=cue_query,
                batch_size=probe_batch_size,
                seq_len=eff_probe_T,
                n_vars=min(8, len(var_toks)),
                n_hops_or_overwrites=max(4, eff_probe_T // 64),
                query_mode=mode,
                needle_depth_frac=depth,
                rng=rng,
                device=dev,
            )
            with amp_ctx:
                last_logits, _, _ = probe_model(xb)  # (B, 1, V)
                loss_kv = F.cross_entropy(last_logits[:, 0, :].float(), yb)
                if lm_anchor_weight > 0.0:
                    lm_starts = rng.integers(0, max_lm_start, size=lm_bs)
                    lm_x_np = np.stack([train_filler_tokens[s : s + eff_probe_T] for s in lm_starts]).astype(np.int64)
                    lm_y_np = np.stack([train_filler_tokens[s + 1 : s + eff_probe_T + 1] for s in lm_starts]).astype(np.int64)
                    _, loss_lm, _ = probe_model(
                        torch.from_numpy(lm_x_np).to(dev),
                        targets=torch.from_numpy(lm_y_np).to(dev),
                    )
                    assert loss_lm is not None
                    loss = loss_kv + float(lm_anchor_weight) * loss_lm.float()
                else:
                    loss = loss_kv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe_model.parameters(), 1.0)
            opt.step()

        max_drift = 0.0
        for name, p in probe_model.named_parameters():
            if name in clock_snaps:
                max_drift = max(max_drift, float((p.detach() - clock_snaps[name]).abs().max().item()))
        u_idx = 0
        for blk in probe_model.blocks:
            if isinstance(blk.attn, HelicalStateGatedGQA):
                cur_u = blk.attn.qkvu.weight.detach()[blk.attn.qkv_dim :, :]
                max_drift = max(max_drift, float((cur_u - u_snaps[u_idx]).abs().max().item()))
                u_idx += 1
        if max_drift != 0.0:
            raise RuntimeError(f"Frozen-clock probe invariant violated: max_clock_param_drift={max_drift} != 0.0")

        mean_act_drift = 0.0
        if g_before:
            probe_model.eval()
            with torch.no_grad(), amp_ctx:
                _, _, post_diags = probe_model(xd_probe, return_diagnostics=True)
            if post_diags:
                g_after = [d["g"].float().cpu() for d in post_diags if d is not None and "g" in d]
                if len(g_after) == len(g_before):
                    mean_act_drift = float(
                        sum((ga - gb).abs().mean().item() for ga, gb in zip(g_after, g_before)) / len(g_before)
                    )

        probed_res = evaluate_gqa_ruler_and_clocks(
            probe_model,
            val_tokens=val_tokens,
            seq_lengths=seq_lengths,
            n_eval=n_eval,
            batch_size=eval_batch_size,
            device=dev,
            evaluate_q_nll=False,
        )
        return {
            "probe_steps": int(probe_steps),
            "probe_seq_len": int(eff_probe_T),
            "lm_anchor_weight": float(lm_anchor_weight),
            "max_clock_param_drift": float(max_drift),
            "mean_clock_activation_drift": round(mean_act_drift, 6),
            **freeze_info,
            **probed_res,
        }
    finally:
        hook_handle = getattr(probe_model, "_frozen_clock_opt_hook", None)
        if hook_handle is not None:
            hook_handle.remove()
        del opt
        del probe_model
        if dev.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 4. End-to-End DDP Pretraining Loop
# ---------------------------------------------------------------------------


def run_training(
    preset: TrainRunPreset,
    arm: str,
    train_tokens: Path | np.ndarray,
    val_prose_tokens: Path | np.ndarray,
    val_code_tokens: Optional[Path | np.ndarray],
    out_dir: Path,
    seed: int = 0,
    use_compile: bool = True,
    eval_interval: int = 250,
    ckpt_interval: int = 500,
    eval_ruler: bool = False,
    device_override: Optional[str] = None,
    allow_token_wrap: bool = False,
) -> Dict[str, Any]:
    is_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_ddp and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank() if is_ddp else 0
    world_size = dist.get_world_size() if is_ddp else 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if device_override is not None:
        device = torch.device(device_override)
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)

    raw_model = GQAScaleTransformer(preset.model_cfg, arm=arm).to(device)
    optimizer = build_optimizer(raw_model, lr=preset.peak_lr, weight_decay=preset.weight_decay, is_cuda=(device.type == "cuda"))

    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = out_dir / f"{arm}_{preset.name}_latest.pt"
    start_step, tokens_seen = load_checkpoint_if_exists(latest_ckpt, raw_model, optimizer)

    exec_model: nn.Module = raw_model
    if use_compile and device.type == "cuda":
        exec_model = torch.compile(exec_model)
    if is_ddp:
        exec_model = DDP(exec_model, device_ids=[local_rank])

    tokens_per_step = preset.global_batch_seqs * preset.seq_len
    total_steps = max(1, math.ceil(preset.total_tokens / float(tokens_per_step)))

    train_ds = SequentialShardedTokenDataset(train_tokens, seq_len=preset.seq_len)
    if not allow_token_wrap and preset.name != "mini_smoke":
        min_required_tokens = total_steps * tokens_per_step + 1
        if len(train_ds.tokens) < min_required_tokens:
            raise ValueError(
                f"Zero-repetition violation for preset={preset.name!r}: train shard has {len(train_ds.tokens):,} tokens, "
                f"but {min_required_tokens:,} non-overlapping tokens are required for {total_steps} steps "
                "(pass --allow-token-wrap to override)."
            )
    val_prose_ds = SequentialShardedTokenDataset(val_prose_tokens, seq_len=preset.seq_len)
    val_code_ds = SequentialShardedTokenDataset(val_code_tokens, seq_len=preset.seq_len) if val_code_tokens is not None else None

    loader = PinnedDoubleBufferLoader(
        dataset=train_ds,
        global_batch_seqs=preset.global_batch_seqs,
        micro_batch_seqs=preset.micro_batch_seqs,
        rank=rank,
        world_size=world_size,
        device=device,
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    @torch.no_grad()
    def _eval_split(ds: SequentialShardedTokenDataset, max_batches: int = 16) -> float:
        raw_model.eval()
        loss_sum = 0.0
        n_b = 0
        for bi in range(max_batches):
            xs, ys = ds.fetch_microbatch_numpy(bi, preset.micro_batch_seqs * world_size, rank, world_size, 0, preset.micro_batch_seqs)
            xt = torch.from_numpy(xs).to(device)
            yt = torch.from_numpy(ys).to(device)
            with amp_ctx:
                _, l_val, _ = raw_model(xt, targets=yt)
                assert l_val is not None
                loss_sum += float(l_val.float().item())
            n_b += 1
        mean_l = torch.tensor([loss_sum / max(1, n_b)], device=device, dtype=torch.float64)
        if is_ddp:
            dist.all_reduce(mean_l, op=dist.ReduceOp.AVG)
        raw_model.train()
        return float(mean_l.item())

    history: List[Dict[str, Any]] = []
    t_run0 = time.perf_counter()
    exec_model.train()

    for step in range(start_step, total_steps):
        lr = cosine_lr(step, total_steps, preset.warmup_steps, preset.peak_lr, preset.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        for acc_i in range(loader.grad_accum):
            sync_ctx = (
                exec_model.no_sync()
                if (is_ddp and isinstance(exec_model, DDP) and acc_i < loader.grad_accum - 1)
                else contextlib.nullcontext()
            )
            xb, yb = loader.get_batch(step, acc_i)
            with sync_ctx, amp_ctx:
                _, loss, _ = exec_model(xb, targets=yb)
                assert loss is not None
                scaled_loss = loss / float(loader.grad_accum)
            scaled_loss.backward()
            step_loss += float(scaled_loss.detach().float().item())

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), preset.grad_clip)
        optimizer.step()
        tokens_seen = (step + 1) * tokens_per_step

        if ((step + 1) % eval_interval == 0) or (step + 1 == total_steps):
            step_loss_t = torch.tensor([step_loss], device=device, dtype=torch.float64)
            if is_ddp:
                dist.all_reduce(step_loss_t, op=dist.ReduceOp.AVG)
            mean_train_loss = float(step_loss_t.item())

            is_final_step = (step + 1) == total_steps
            toks_per_eval_batch = max(1, preset.micro_batch_seqs * world_size * preset.seq_len)
            if is_final_step and preset.name != "mini_smoke":
                prose_batches = max(1, (len(val_prose_ds.tokens) - 1) // toks_per_eval_batch)
                code_batches = (
                    max(1, (len(val_code_ds.tokens) - 1) // toks_per_eval_batch) if val_code_ds is not None else 0
                )
            else:
                prose_batches = 16
                code_batches = 16

            val_prose_nll = _eval_split(val_prose_ds, max_batches=prose_batches)
            val_code_nll = (
                _eval_split(val_code_ds, max_batches=code_batches) if val_code_ds is not None else val_prose_nll
            )
            combined_nll = 0.85 * val_prose_nll + 0.15 * val_code_nll
            dt = max(1e-6, time.perf_counter() - t_run0)
            tok_s = ((step + 1 - start_step) * tokens_per_step) / dt
            rec = {
                "step": step + 1,
                "tokens_seen": tokens_seen,
                "train_loss": round(mean_train_loss, 4),
                "val_prose_nll": round(val_prose_nll, 4),
                "val_code_nll": round(val_code_nll, 4),
                "val_combined_nll": round(combined_nll, 4),
                "val_full_shard": bool(is_final_step and preset.name != "mini_smoke"),
                "lr": round(lr, 7),
                "tok_per_sec": round(tok_s, 1),
            }
            history.append(rec)
            if rank == 0:
                print(
                    f"[{arm} step {step+1}/{total_steps}] tok={tokens_seen:,} "
                    f"train={rec['train_loss']:.4f} prose={val_prose_nll:.4f} code={val_code_nll:.4f} "
                    f"comb={combined_nll:.4f} ({tok_s:,.0f} tok/s)",
                    flush=True,
                )

        if rank == 0 and (((step + 1) % ckpt_interval == 0) or (step + 1 == total_steps)):
            save_atomic_checkpoint(latest_ckpt, raw_model, optimizer, step + 1, tokens_seen, preset)

    if history:
        last_rec = history[-1]
        summary_final = {
            "final_val_prose_nll": last_rec["val_prose_nll"],
            "final_val_code_nll": last_rec["val_code_nll"],
            "final_val_combined_nll": last_rec["val_combined_nll"],
        }
    else:
        summary_final = {}

    summary: Dict[str, Any] = {
        "preset": preset.name,
        "arm": arm,
        "params": raw_model.count_parameters(),
        "layer_dffs": raw_model.layer_dffs,
        "total_steps": total_steps,
        "tokens_seen": tokens_seen,
        **summary_final,
        "history": history,
    }

    if rank == 0:
        unprobed_path = out_dir / f"{arm}_{preset.name}_unprobed_final.pt"
        save_atomic_checkpoint(unprobed_path, raw_model, optimizer, total_steps, tokens_seen, preset)

    # Tear down DDP and free optimizer/DDP buffers BEFORE rank-0 long-context RULER/probing
    # (prevents 10-min NCCL watchdog aborts on ranks 1..7 and frees ~14 GB VRAM on cuda:0 for 64k eval).
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    del exec_model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if rank == 0:
        if eval_ruler:
            is_smoke = preset.name == "mini_smoke"
            eval_lens = (preset.seq_len, preset.seq_len * 2) if is_smoke else (4096, 16384, 32768, 65536)
            summary["zero_shot_ruler"] = evaluate_gqa_ruler_and_clocks(
                raw_model,
                val_tokens=val_prose_ds.tokens,
                seq_lengths=eval_lens,
                n_eval=4 if is_smoke else 64,
                batch_size=2 if is_smoke else 4,
                device=device,
            )
            summary["frozen_clock_probed_ruler"] = run_frozen_clock_gqa_ruler_probe(
                raw_model=raw_model,
                train_filler_tokens=train_ds.tokens,
                val_tokens=val_prose_ds.tokens,
                probe_seq_len=min(preset.seq_len, 1024),
                seq_lengths=eval_lens,
                probe_steps=2 if is_smoke else 400,
                probe_batch_size=2 if is_smoke else 8,
                n_eval=4 if is_smoke else 64,
                eval_batch_size=2 if is_smoke else 4,
                device=device,
            )
        (out_dir / f"{arm}_{preset.name}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-GPU 350M & 1.2B GQA Scaling Runner")
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("./data_gqa_mix"))
    parser.add_argument("--target-train-tokens", type=int, default=8_500_000_000)
    parser.add_argument("--preset", type=str, default="stage1_350m")
    parser.add_argument("--arm", type=str, default="helical_gqa_v21", choices=VALID_GQA_ARMS)
    parser.add_argument("--out-dir", type=Path, default=Path("./checkpoints_gqa"))
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--eval-ruler", action="store_true")
    parser.add_argument("--allow-token-wrap", action="store_true")
    args = parser.parse_args()

    if args.prepare_data:
        meta = build_mixed_pretrain_shards(args.data_dir, target_train_tokens=args.target_train_tokens)
        print(json.dumps(meta, indent=2), flush=True)
        return

    preset = get_preset(args.preset, total_tokens_override=args.total_tokens)
    code_bin = args.data_dir / "val_code.bin"
    run_training(
        preset=preset,
        arm=args.arm,
        train_tokens=args.data_dir / "train_mixed.bin",
        val_prose_tokens=args.data_dir / "val_prose.bin",
        val_code_tokens=code_bin if code_bin.exists() else None,
        out_dir=args.out_dir,
        seed=args.seed,
        use_compile=not args.no_compile,
        eval_ruler=args.eval_ruler,
        allow_token_wrap=args.allow_token_wrap,
    )


if __name__ == "__main__":
    main()
