#!/usr/bin/env python3
"""Generate Figure 2 (paper/figures/fig2_pareto_and_selective_rope.pdf) directly from committed JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT_PDF = Path(__file__).resolve().parent / "figures" / "fig2_pareto_and_selective_rope.pdf"

d_c1b = json.loads((REPO / "results" / "v068_strict_2k_unified_c1b.json").read_text())
d_d1 = json.loads((REPO / "results" / "v067_counterfactual_calibration.json").read_text())
d_d2 = json.loads((REPO / "results" / "v067_vault_attention_audit.json").read_text())
d_p3 = json.loads((REPO / "results" / "phase3a_scout_s0_h100.json").read_text())

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.65), dpi=300)
fig.subplots_adjust(wspace=0.30, left=0.055, right=0.985, top=0.87, bottom=0.17)

# ------------------------------------------------------------------
# Panel A: 16k Retention-vs.-Interference Pareto Frontier
# ------------------------------------------------------------------
ax = axes[0]
ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
ax.grid(True, linestyle=":", alpha=0.35, zorder=0)

pts = [
    (
        "Role-Split No-V (+vm)",
        d_c1b["models"]["split_ema2_rolesplit_qk_60_4_vault_mscale_s0"]["buckets"]["all_target"]["paired_trunc2k_minus_intact"]["mean"],
        d_d1["d1a_calibrated_single_fact"]["split_ema2_rolesplit_qk_60_4_vault_mscale_s0"]["T16384"]["cal_neutral"]["both_way_acc"] * 100,
        "#0b7285", "o", (0, 10), "center", True,
    ),
    (
        "Role-Split No-V (raw)",
        d_c1b["models"]["split_ema2_rolesplit_qk_60_4_s0"]["buckets"]["all_target"]["paired_trunc2k_minus_intact"]["mean"],
        d_d1["d1a_calibrated_single_fact"]["split_ema2_rolesplit_qk_60_4_s0"]["T16384"]["cal_neutral"]["both_way_acc"] * 100,
        "#0b7285", "o", (-8, -2), "right", False,
    ),
    (
        "Prop-2 Floor 3-Vault (+vm)",
        d_p3["arms"]["p2floor_3v"]["c1b_vm"]["buckets"]["all_target"]["paired_trunc2k_minus_intact"]["mean"],
        d_p3["arms"]["p2floor_3v"]["d1a_vm"]["T16384"]["cal_neutral"]["both_way_acc"] * 100,
        "#1b9e77", "D", (-8, 6), "right", True,
    ),
    (
        "Prop-2 Floor 2-Vault (+vm)",
        d_p3["arms"]["p2floor_2v"]["c1b_vm"]["buckets"]["all_target"]["paired_trunc2k_minus_intact"]["mean"],
        d_p3["arms"]["p2floor_2v"]["d1a_vm"]["T16384"]["cal_neutral"]["both_way_acc"] * 100,
        "#1b9e77", "s", (-8, 12), "right", False,
    ),
    (
        "FoX",
        d_c1b["models"]["fox_dekker_scalar_s0"]["buckets"]["all_target"]["paired_trunc2k_minus_intact"]["mean"],
        d_d1["d1a_calibrated_single_fact"]["fox_dekker_scalar_s0"]["T16384"]["cal_neutral"]["both_way_acc"] * 100,
        "#d95f02", "^", (6, 5), "left", False,
    ),
    (
        "Selective RoPE + FoX",
        d_p3["arms"]["selective_rope_fox"]["c1b_raw"]["buckets"]["all_target"]["paired_trunc2k_minus_intact"]["mean"],
        d_p3["arms"]["selective_rope_fox"]["d1a_raw"]["T16384"]["cal_neutral"]["both_way_acc"] * 100,
        "#e7298a", "P", (-8, -10), "right", True,
    ),
    (
        "Static Q/K",
        d_c1b["models"]["static_hetero_dekker_qk_60_4_s0"]["buckets"]["all_target"]["paired_trunc2k_minus_intact"]["mean"],
        d_d1["d1a_calibrated_single_fact"]["static_hetero_dekker_qk_60_4_s0"]["T16384"]["cal_neutral"]["both_way_acc"] * 100,
        "#7570b3", "X", (-7, 0), "right", False,
    ),
    (
        "Static +V\n(train-cal)",
        d_p3["arms"]["static_v_traincal"]["c1b_vm"]["buckets"]["all_target"]["paired_trunc2k_minus_intact"]["mean"],
        d_p3["arms"]["static_v_traincal"]["d1a_vm"]["T16384"]["cal_neutral"]["both_way_acc"] * 100,
        "#6c757d", "v", (0, 14), "center", False,
    ),
]

# Draw Pareto curve connecting frontier points
frontier_x = [pts[0][1], pts[2][1], pts[3][1], pts[4][1], pts[5][1]]
frontier_y = [pts[0][2], pts[2][2], pts[3][2], pts[4][2], pts[5][2]]
ax.plot(frontier_x, frontier_y, color="#2b8a3e", linestyle="-", linewidth=1.3, alpha=0.45, zorder=2)

for label, xv, yv, col, mk, offset, ha, bold in pts:
    ax.scatter(
        [xv], [yv], color=col, marker=mk, s=56 if bold else 40,
        edgecolors="white" if bold else col, linewidth=0.8, zorder=4,
    )
    ax.annotate(
        label, (xv, yv), xytext=offset, textcoords="offset points",
        fontsize=6.8, fontweight="bold" if bold else "normal", color=col if bold else "#333333",
        ha=ha, va="center",
    )

# Note off-scale oracle Static YaRN neatly in open middle-left space
ax.text(
    -0.163, 41.5,
    "Oracle Static YaRN:\n53.9% at -0.305 nats\n(off left axis)",
    fontsize=6.4, color="#555555",
    bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#cccccc", lw=0.7),
    va="top", ha="left",
)

ax.set_xlim(-0.170, 0.032)
ax.set_xticks([-0.15, -0.10, -0.05, 0.00])
ax.set_ylim(-8, 76)
ax.set_xlabel(r"All-Target $2\mathrm{k} - 16\mathrm{k}$ NLL (nats $\uparrow$, $>0$ beats 2k)")
ax.set_ylabel("16k Calibrated Both-Way Acc. (% ↑)")
ax.set_title("(A) 16k Retention-vs.-Interference Frontier", fontweight="bold")

# ------------------------------------------------------------------
# Panel B: Counterfactual Both-Way Accuracy Across 1k -> 16k
# ------------------------------------------------------------------
ax = axes[1]
horizons = ["T1024", "T2048", "T4096", "T8192", "T16384"]
xs = np.arange(len(horizons))
xlabels = ["1k", "2k", "4k", "8k", "16k"]

series = [
    ("Role-Split No-V (+vm)", [d_d1["d1a_calibrated_single_fact"]["split_ema2_rolesplit_qk_60_4_vault_mscale_s0"][h]["cal_neutral"]["both_way_acc"] * 100 for h in horizons], "#0b7285", "o", "-", 2.0),
    ("Prop-2 Floor 3-Vault (+vm)", [d_p3["arms"]["p2floor_3v"]["d1a_vm"][h]["cal_neutral"]["both_way_acc"] * 100 for h in horizons], "#1b9e77", "D", "-", 1.8),
    ("Selective RoPE + FoX", [d_p3["arms"]["selective_rope_fox"]["d1a_raw"][h]["cal_neutral"]["both_way_acc"] * 100 for h in horizons], "#e7298a", "P", "--", 1.8),
    ("Static YaRN (oracle L)", [d_d1["d1a_calibrated_single_fact"]["standard_rope_static_yarn_s0"][h]["cal_neutral"]["both_way_acc"] * 100 for h in horizons], "#666666", "s", ":", 1.4),
    ("FoX (scalar)", [d_d1["d1a_calibrated_single_fact"]["fox_dekker_scalar_s0"][h]["cal_neutral"]["both_way_acc"] * 100 for h in horizons], "#d95f02", "^", "-.", 1.4),
    ("Static Q/K (train-cal)", [d_d1["d1a_calibrated_single_fact"]["static_hetero_dekker_qk_60_4_s0"][h]["cal_neutral"]["both_way_acc"] * 100 for h in horizons], "#7570b3", "x", ":", 1.3),
]

ax.grid(True, linestyle=":", alpha=0.35, zorder=0)
for label, ys, col, mk, ls, lw in series:
    ax.plot(xs, ys, label=label, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.5, zorder=3)

ax.annotate(
    "Sel-RoPE+FoX cliff:\n98.4% (4k) → 3.1% (16k)",
    xy=(2.50, 56.0), xytext=(2.52, 91.0),
    fontsize=6.3, color="#c2255c", fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.22", fc="#fff0f6", ec="#f783ac", lw=0.7),
    arrowprops=dict(arrowstyle="->", color="#c2255c", lw=0.9),
)
ax.set_xticks(xs)
ax.set_xticklabels(xlabels)
ax.set_ylim(-3, 106)
ax.set_xlabel("Context Horizon (Trained at 1k)")
ax.set_ylabel("Calibrated Both-Way Acc. (% ↑)")
ax.set_title("(B) Distant-Fact Recall Across Horizons", fontweight="bold")
ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=6.4)

# ------------------------------------------------------------------
# Panel C: Per-Head 16k Distant Mass Before vs. After Prop-2 Floor
# ------------------------------------------------------------------
ax = axes[2]
heads = np.arange(12)
dm_before = d_d2["models"]["split_ema2_rolesplit_qk_60_4_vault_mscale_s0"]["d2a_attention_mass"]["buckets"]["all_target"]["per_head_layer_avg_dist_mass"]
dm_after = d_p3["arms"]["p2floor_3v"]["d2_vm"]["d2a_attention_mass"]["buckets"]["all_target"]["per_head_layer_avg_dist_mass"]

w = 0.38
ax.grid(True, axis="y", linestyle=":", alpha=0.35, zorder=0)
ax.axvspan(-0.5, 2.5, color="#e6fcf5", alpha=0.75, zorder=0)
ax.axvspan(2.5, 6.5, color="#fff4e6", alpha=0.75, zorder=0)
ax.axvline(2.5, color="#c92a2a", linestyle="--", linewidth=0.9, zorder=2)
ax.bar(heads - w / 2, dm_before, width=w, color="#d95f02", alpha=0.85, label="Unfloored Role-Split (+vm)", zorder=3)
ax.bar(heads + w / 2, dm_after, width=w, color="#0b7285", alpha=0.90, label="Prop-2 Floored 3-Vault (+vm)", zorder=3)

ax.text(1.0, 0.89, "Vaults\n(0–2)", ha="center", va="top", fontsize=6.8, color="#087f5b", fontweight="bold")
ax.text(4.6, 0.89, "Shadow (3–6)\n148× ↓", ha="center", va="top", fontsize=6.8, color="#d9480f", fontweight="bold")
ax.text(9.2, 0.89, "Fast Rulers\n(7–11)", ha="center", va="top", fontsize=6.8, color="#495057")

ax.set_xticks(heads)
ax.set_xticklabels([str(h) for h in heads])
ax.set_ylim(0, 0.94)
ax.set_xlabel("Attention Head Index $h$ (12-Layer Mean)")
ax.set_ylabel(r"16k Distant Mass ($n < 14{,}336$)")
ax.set_title("(C) Prop-2 Floor Eliminates Shadow Vaults", fontweight="bold")
ax.legend(loc="center right", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=6.4)

fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"Saved {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")
