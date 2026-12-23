"""Statistical aggregation and diagnostic analyzer for State-Gated RoPE benchmark results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def fmt_ms(entry: Dict[str, Any]) -> str:
    return f"{entry['mean']:.3f} ± {entry['std']:.3f}"


def paired_wins(a_vals: List[float], b_vals: List[float], tol: float = 1e-4) -> str:
    wins = sum(1 for a, b in zip(a_vals, b_vals) if a > b + tol)
    ties = sum(1 for a, b in zip(a_vals, b_vals) if abs(a - b) <= tol)
    losses = len(a_vals) - wins - ties
    diff = float(np.mean(np.array(a_vals) - np.array(b_vals)))
    return f"{diff:+.3f} ({wins}W/{ties}T/{losses}L)"


def analyze_file(path: Path) -> str:
    data = json.loads(path.read_text())
    summary = data["summary"]
    lines: List[str] = []
    lines.append(f"# Raw Diagnostic Tables (`{path.name}`, wall={data['total_wall_sec']}s)\n")

    arm_order = [
        "standard_rope",
        "standard_rope_qkv",
        "unary_gated_qk",
        "scalar_forget",
        "state_gated_qk",
        "state_gated_qkv",
        "v2_spiral_qkv",
        "v2_gram_qkv",
        "v2_full_qkv",
    ]

    if "mqar" in summary:
        s = summary["mqar"]
        arms = [a for a in arm_order if a in s]
        lines.append("## Benchmark 1: Variable-Filler Associative Recall (`mqar`)\n")
        cols = [
            "rep_L16",
            "rep_L48",
            "rep_L128",
            "rep_L256",
            "rep_L384",
            "motif2_L128",
            "motif2_L256",
            "nonrep_L48",
            "nonrep_L128",
            "nonrep_L256",
        ]
        lines.append("| Arm | Params | " + " | ".join(cols) + " |")
        lines.append("|---|---:|" + "|".join(["---:"] * len(cols)) + "|")
        for a in arms:
            row = [f"`{a}`", f"{s[a]['params']:,d}"] + [fmt_ms(s[a][c]) for c in cols]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        if "state_gated_qk" in s and "standard_rope" in s:
            for c in ["rep_L256", "rep_L384", "motif2_L256", "nonrep_L48"]:
                lines.append(
                    f"- `state_gated_qk - standard_rope` on `{c}`: "
                    f"{paired_wins(s['state_gated_qk'][c]['per_seed'], s['standard_rope'][c]['per_seed'])}"
                )
        if "state_gated_qk" in s and "unary_gated_qk" in s:
            for c in ["rep_L256", "rep_L384"]:
                lines.append(
                    f"- `state_gated_qk - unary_gated_qk` on `{c}`: "
                    f"{paired_wins(s['state_gated_qk'][c]['per_seed'], s['unary_gated_qk'][c]['per_seed'])}"
                )
        lines.append("")

    if "kv_overwrite" in summary:
        s = summary["kv_overwrite"]
        arms = [a for a in arm_order if a in s]
        lines.append("## Benchmark 2: Key-Value Overwrite & Untouched Retention (`kv_overwrite`)\n")
        cols = [
            "id_rep_overwritten_acc",
            "id_rep_stale_err",
            "id_rep_untouched_acc",
            "id_nonrep_overwritten_acc",
            "id_nonrep_untouched_acc",
            "ood_rep_L256_overwritten_acc",
            "ood_rep_L256_untouched_acc",
            "ood_updates24_nonrep_overwritten_acc",
            "ood_updates24_nonrep_stale_err",
            "ood_updates24_nonrep_untouched_acc",
        ]
        lines.append("| Arm | " + " | ".join(cols) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
        for a in arms:
            row = [f"`{a}`"] + [fmt_ms(s[a][c]) for c in cols]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        if "state_gated_qkv" in s and "state_gated_qk" in s:
            for c in [
                "id_nonrep_overwritten_acc",
                "ood_rep_L256_overwritten_acc",
                "ood_updates24_nonrep_overwritten_acc",
                "ood_updates24_nonrep_stale_err",
                "ood_updates24_nonrep_untouched_acc",
            ]:
                lines.append(
                    f"- `state_gated_qkv - state_gated_qk` on `{c}`: "
                    f"{paired_wins(s['state_gated_qkv'][c]['per_seed'], s['state_gated_qk'][c]['per_seed'])}"
                )
        if "state_gated_qk" in s and "scalar_forget" in s:
            for c in [
                "ood_updates24_nonrep_untouched_acc",
                "ood_updates24_nonrep_overwritten_acc",
                "ood_rep_L256_untouched_acc",
            ]:
                lines.append(
                    f"- `state_gated_qk - scalar_forget` on `{c}`: "
                    f"{paired_wins(s['state_gated_qk'][c]['per_seed'], s['scalar_forget'][c]['per_seed'])}"
                )
        lines.append("")

    if "semantic_offset" in summary:
        s = summary["semantic_offset"]
        arms = [a for a in arm_order if a in s]
        lines.append("## Benchmark 3: Bandpass Semantic-Offset Recall (`semantic_offset`)\n")
        cols = [
            "fixed1_all",
            "fixed1_interior",
            "id_dwell5_all",
            "id_dwell5_near_k12",
            "id_dwell5_interior_k468",
            "ood_dwell12_all",
            "ood_dwell12_interior_k468",
        ]
        lines.append("| Arm | " + " | ".join(cols) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
        for a in arms:
            row = [f"`{a}`"] + [fmt_ms(s[a][c]) for c in cols]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        if "state_gated_qk" in s:
            for base in ["standard_rope", "unary_gated_qk", "scalar_forget"]:
                if base in s:
                    for c in ["id_dwell5_interior_k468", "ood_dwell12_interior_k468"]:
                        lines.append(
                            f"- `state_gated_qk - {base}` on `{c}`: "
                            f"{paired_wins(s['state_gated_qk'][c]['per_seed'], s[base][c]['per_seed'])}"
                        )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("json_path", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = analyze_file(args.json_path)
    print(report)
    if args.out is not None:
        args.out.write_text(report)


if __name__ == "__main__":
    main()
