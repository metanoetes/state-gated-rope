"""Data generators for the three pre-registered State-Gated RoPE benchmarks.

All content tokens (keys, values, states, and distractors) share the exact same
content vocabulary [0, V - 1] (V = 64) so stateless token-ID filters cannot cheat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

CONTENT_VOCAB = 64
QUERY_TOK = 64
# Offset cue tokens for Benchmark 3: OFFSET_1 .. OFFSET_8 -> token IDs 65 .. 72
OFFSET_BASE_TOK = 65
TOTAL_VOCAB = 74


def _distribute_lengths(total_len: int, n_slots: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly partition total_len >= 0 integer tokens across n_slots >= 1 slots."""
    if total_len <= 0:
        return np.zeros(n_slots, dtype=np.int64)
    if n_slots == 1:
        return np.array([total_len], dtype=np.int64)
    cuts = np.sort(rng.integers(0, total_len + 1, size=n_slots - 1))
    parts = np.diff(np.concatenate(([0], cuts, [total_len])))
    return parts


def _make_distractor_span(
    length: int,
    pool: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> List[int]:
    """Generate a distractor span of exact `length` from allowed content tokens `pool`."""
    if length <= 0:
        return []
    if mode == "rep":
        # Contiguous repeated bursts of content tokens (mean burst ~12-24 tokens)
        out: List[int] = []
        while len(out) < length:
            rem = length - len(out)
            burst = rem if rem <= 8 else int(rng.integers(8, min(32, rem) + 1))
            tok = int(pool[rng.integers(0, len(pool))])
            out.extend([tok] * burst)
        return out[:length]
    elif mode == "rep_motif2":
        # 2-token repeating motif (a b a b ...) from content pool
        out = []
        while len(out) < length:
            rem = length - len(out)
            burst = rem if rem <= 12 else int(rng.integers(12, min(40, rem) + 1))
            pair = rng.choice(pool, size=2, replace=False)
            motif = [int(pair[i % 2]) for i in range(burst)]
            out.extend(motif)
        return out[:length]
    elif mode == "nonrep":
        # Non-repetitive random stream from pool (no adjacent duplicates)
        out = []
        prev = -1
        for _ in range(length):
            tok = int(pool[rng.integers(0, len(pool))])
            if tok == prev:
                tok = int(pool[(int(np.where(pool == tok)[0][0]) + 1) % len(pool)])
            out.append(tok)
            prev = tok
        return out
    else:
        raise ValueError(f"Unknown distractor mode {mode!r}")


def generate_mqar_batch(
    batch_size: int,
    filler_len: int,
    mode: str,
    rng: np.random.Generator,
    n_pairs: int = 8,
    n_queries: int = 1,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Benchmark 1: Variable-Filler Multi-Query Associative Recall (interleaved KV + filler).

    When `n_queries == 1` (evaluation): ends at `... QUERY k_q`, returns `(x, y, None)`.
    When `n_queries > 1` (multi-query training): appends `QUERY k_1 v_1 ... QUERY k_Q`,
    returns `(x, y_matrix (B, Q), q_positions (Q,))`.
    """
    assert 1 <= n_queries <= n_pairs
    prefix_len = 2 * n_pairs + filler_len
    tail_len = 2 if n_queries == 1 else (3 * n_queries - 1)
    seq_len = prefix_len + tail_len
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size, n_queries), dtype=np.int64)
    all_toks = np.arange(CONTENT_VOCAB)

    for b in range(batch_size):
        keys = rng.choice(all_toks, size=n_pairs, replace=False)
        vals = rng.integers(0, CONTENT_VOCAB, size=n_pairs)
        distractor_pool = np.setdiff1d(all_toks, keys, assume_unique=True)

        slot_lens = _distribute_lengths(filler_len, n_pairs, rng)
        seq: List[int] = []
        for i in range(n_pairs):
            seq.append(int(keys[i]))
            seq.append(int(vals[i]))
            if slot_lens[i] > 0:
                seq.extend(_make_distractor_span(int(slot_lens[i]), distractor_pool, mode, rng))

        q_indices = rng.choice(n_pairs, size=n_queries, replace=False)
        for qi_pos, q_idx in enumerate(q_indices):
            seq.append(QUERY_TOK)
            seq.append(int(keys[q_idx]))
            ys[b, qi_pos] = int(vals[q_idx])
            if qi_pos < n_queries - 1:
                seq.append(int(vals[q_idx]))
        xs[b] = seq

    x_t = torch.from_numpy(xs).to(device=device, dtype=torch.long)
    if n_queries == 1:
        return x_t, torch.from_numpy(ys[:, 0]).to(device=device, dtype=torch.long), None
    q_pos = torch.tensor([prefix_len + 3 * q + 1 for q in range(n_queries)], device=device, dtype=torch.long)
    return x_t, torch.from_numpy(ys).to(device=device, dtype=torch.long), q_pos


@dataclass
class OverwriteBatch:
    x: torch.Tensor
    y: torch.Tensor
    is_overwritten: torch.Tensor  # bool (B,) or (B, Q)
    stale_vals: List[List[int]]   # older overwritten values for single-query eval
    q_positions: Optional[torch.Tensor] = None


def generate_kv_overwrite_batch(
    batch_size: int,
    n_updates: int,
    filler_len: int,
    mode: str,
    rng: np.random.Generator,
    n_keys: int = 8,
    query_split: str = "mixed",  # "mixed" | "overwritten" | "untouched"
    n_queries: int = 1,
    device: str = "cpu",
) -> OverwriteBatch:
    """Benchmark 2: Key-Value Overwrite & Long-Horizon Untouched Recall.

    - All `n_keys` (default 8) written initially.
    - Half (`n_keys // 2` = 4) are overwritten across `n_updates` events with new distinct values.
    - Half (`n_keys // 2` = 4) remain untouched after the initial write block.
    - When `n_queries > 1` (training, e.g. 4 = 2 overwritten + 2 untouched), supervises all Q queries
      in one forward pass; when `n_queries == 1` (eval), ends cleanly at `QUERY k_q`.
    """
    prefix_len = 2 * n_keys + 2 * n_updates + filler_len
    tail_len = 2 if n_queries == 1 else (3 * n_queries - 1)
    seq_len = prefix_len + tail_len
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size, n_queries), dtype=np.int64)
    is_ov = np.zeros((batch_size, n_queries), dtype=bool)
    stale_list: List[List[int]] = []
    all_toks = np.arange(CONTENT_VOCAB)
    half = n_keys // 2

    for b in range(batch_size):
        keys = rng.choice(all_toks, size=n_keys, replace=False)
        init_vals = rng.integers(0, CONTENT_VOCAB, size=n_keys)
        distractor_pool = np.setdiff1d(all_toks, keys, assume_unique=True)

        active_keys = keys[:half]
        untouched_keys = keys[half:]

        history: Dict[int, List[int]] = {int(k): [int(v)] for k, v in zip(keys, init_vals)}

        init_order = rng.permutation(n_keys)
        seq: List[int] = []
        for idx in init_order:
            seq.append(int(keys[idx]))
            seq.append(int(init_vals[idx]))

        update_key_seq: List[int] = []
        if n_updates >= half:
            update_key_seq.extend([int(k) for k in rng.permutation(active_keys)])
            rem = n_updates - half
            if rem > 0:
                update_key_seq.extend([int(active_keys[i]) for i in rng.integers(0, half, size=rem)])
            rng.shuffle(update_key_seq)
        else:
            update_key_seq = [int(active_keys[i]) for i in rng.integers(0, half, size=n_updates)]

        slot_lens = _distribute_lengths(filler_len, max(1, n_updates), rng)
        if n_updates == 0 and filler_len > 0:
            seq.extend(_make_distractor_span(filler_len, distractor_pool, mode, rng))

        for u_idx, uk in enumerate(update_key_seq):
            prev_vals = set(history[uk])
            cand = int(rng.integers(0, CONTENT_VOCAB))
            while cand in prev_vals:
                cand = (cand + 1) % CONTENT_VOCAB
            history[uk].append(cand)
            seq.append(uk)
            seq.append(cand)
            if slot_lens[u_idx] > 0:
                seq.extend(_make_distractor_span(int(slot_lens[u_idx]), distractor_pool, mode, rng))

        if n_queries == 1:
            if query_split == "overwritten":
                choose_ov = True
            elif query_split == "untouched":
                choose_ov = False
            else:
                choose_ov = bool(rng.integers(0, 2) == 0)
            if choose_ov and len(active_keys) > 0:
                qk = int(active_keys[rng.integers(0, len(active_keys))])
            else:
                qk = int(untouched_keys[rng.integers(0, len(untouched_keys))])
            q_keys = [qk]
        else:
            n_ov = n_queries // 2
            n_un = n_queries - n_ov
            ov_sel = rng.choice(active_keys, size=min(n_ov, len(active_keys)), replace=False)
            un_sel = rng.choice(untouched_keys, size=min(n_un, len(untouched_keys)), replace=False)
            q_keys = [int(k) for k in np.concatenate([ov_sel, un_sel])]
            rng.shuffle(q_keys)

        for qi_pos, qk in enumerate(q_keys):
            seq.append(QUERY_TOK)
            seq.append(qk)
            ys[b, qi_pos] = history[qk][-1]
            is_ov[b, qi_pos] = len(history[qk]) > 1
            if qi_pos < n_queries - 1:
                seq.append(history[qk][-1])
        xs[b] = seq
        stale_list.append(history[q_keys[0]][:-1])

    x_t = torch.from_numpy(xs).to(device=device, dtype=torch.long)
    if n_queries == 1:
        return OverwriteBatch(
            x=x_t,
            y=torch.from_numpy(ys[:, 0]).to(device=device, dtype=torch.long),
            is_overwritten=torch.from_numpy(is_ov[:, 0]).to(device=device),
            stale_vals=stale_list,
            q_positions=None,
        )
    q_pos = torch.tensor([prefix_len + 3 * q + 1 for q in range(n_queries)], device=device, dtype=torch.long)
    return OverwriteBatch(
        x=x_t,
        y=torch.from_numpy(ys).to(device=device, dtype=torch.long),
        is_overwritten=torch.from_numpy(is_ov).to(device=device),
        stale_vals=stale_list,
        q_positions=q_pos,
    )


def generate_semantic_offset_batch(
    batch_size: int,
    max_dwell: int,
    rng: np.random.Generator,
    n_states: int = 16,
    allowed_offsets: Tuple[int, ...] = (1, 2, 4, 6, 8),
    fixed_dwell: bool = False,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Benchmark 3: Bandpass Semantic-Offset Recall across variable-dwell state streams.

    Stream has `n_states` distinct consecutive semantic states s_0 .. s_{n_states - 1}.
    Each state s_i repeats for dwell length r_i >= 1 drawn via random composition of total_tokens (scaled by max_dwell).
    To keep batch tensor rectangular with ZERO padding tokens, all examples in a batch share
    the same total token length `total_tokens` (sampled per batch around the mean dwell),
    with individual per-state dwells r_i >= 1 summing to `total_tokens` via random composition!
    Query token OFFSET_k asks for s_{n_states - 1 - k} (so OFFSET_1 is previous distinct state,
    OFFSET_4 is 4 semantic transitions prior to the final state, etc.).
    """
    if fixed_dwell:
        total_tokens = n_states * max_dwell
    else:
        min_tot = n_states * 1
        max_tot = n_states * max_dwell
        # Sample batch sequence length across the full valid range
        low = max(min_tot, int(round(n_states * (1 + max_dwell) * 0.35)))
        high = min(max_tot, int(round(n_states * (1 + max_dwell) * 0.75)))
        total_tokens = int(rng.integers(low, high + 1))

    seq_len = total_tokens + 1
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size,), dtype=np.int64)
    ks = np.empty((batch_size,), dtype=np.int64)
    all_toks = np.arange(CONTENT_VOCAB)

    for b in range(batch_size):
        states = rng.choice(all_toks, size=n_states, replace=False)
        if fixed_dwell:
            dwells = np.full(n_states, max_dwell, dtype=np.int64)
        else:
            # Each state gets >= 1 token, plus random composition partition of (total_tokens - n_states)
            extra = _distribute_lengths(total_tokens - n_states, n_states, rng)
            dwells = 1 + extra

        seq: List[int] = []
        for s_tok, dw in zip(states, dwells):
            seq.extend([int(s_tok)] * int(dw))

        k = int(allowed_offsets[rng.integers(0, len(allowed_offsets))])
        offset_tok = OFFSET_BASE_TOK + (k - 1)
        seq.append(offset_tok)
        xs[b] = seq
        ys[b] = int(states[n_states - 1 - k])
        ks[b] = k

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
        torch.from_numpy(ks).to(device=device, dtype=torch.long),
    )
