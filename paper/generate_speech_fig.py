#!/usr/bin/env python3
"""Generate Speech Codec Figure 4 (paper/figures/fig5_cross_modality_audio_124m.pdf)
directly from committed JSONs with descriptive architecture names."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
PROV = REPO / "results" / "cross_repo_provenance"
OUT_PDF = Path(__file__).resolve().parent / "figures" / "fig5_cross_modality_audio_124m.pdf"

a7 = json.loads((PROV / "audio_codec_124m_7arm_closure.json").read_text())["runs"]
a8 = json.loads((PROV / "audio_codec_124m_arm8_nope_vault.json").read_text())["run"]
by_arm = {r["arm"]: r for r in a7}
by_arm[a8["arm"]] = a8

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

C_TEAL = "#0F766E"
C_TEAL_LT = "#14B8A6"
C_ORANGE = "#EA580C"
C_BLUE = "#0284C7"
C_RED = "#DC2626"
C_SLATE = "#64748B"

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.65), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0, 1.05]})
fig.subplots_adjust(wspace=0.33, left=0.14, right=0.985, top=0.86, bottom=0.19)

# Panel A: 8-Arm 124.8M Mimi Audio ID vs 16k NLL
order_a = [
    ("standard_rope", "Std RoPE", C_SLATE, False),
    ("cd_rope_causal", "CD-RoPE (causal)", C_SLATE, False),
    ("fox_dekker_scalar", "FoX (Dekker)", C_ORANGE, False),
    ("helical_gqa_v21", "Helical (text def.)", C_SLATE, False),
    ("helical_gqa_v21_deadzone", "Helical + deadzone", C_SLATE, False),
    ("decoupled_ema_rot_linear_forget", "Decoupled EMA+Fgt", C_BLUE, False),
    ("split_ema2_nope_vault_audio", "NoPE-Vault Split-EMA2", C_TEAL, True),
    ("split_ema2_linear_audio", "Split-EMA2 Audio", C_TEAL, True),
]
ys = np.arange(len(order_a))[::-1]
ax1.grid(True, axis="x", linestyle=":", alpha=0.35, zorder=0)
for y, (k, lbl, col, bold) in zip(ys, order_a):
    id_nll = by_arm[k]["test_id"]["nll_nats"]
    e16_nll = by_arm[k]["single_chapter_extrap"]["T16384"]["overall_nll"]
    line_col = C_RED if e16_nll > 4.0 else col
    ax1.plot([id_nll, e16_nll], [y, y], color=line_col, lw=2.0, zorder=2)
    ax1.scatter([id_nll], [y], facecolors="white", edgecolors="#0F172A", s=34, lw=1.1, zorder=4)
    ax1.scatter([e16_nll], [y], color=line_col, s=36, zorder=4)
    if e16_nll > 4.0:
        ax1.text(e16_nll - 0.005, y + 0.18, f"{e16_nll:.3f}", ha="right", va="bottom", fontsize=6.4, color=C_RED, fontweight="bold")
    else:
        ax1.text(e16_nll + 0.012, y, f"{id_nll:.3f} → {e16_nll:.3f}", ha="left", va="center", fontsize=6.3, color=col if bold else "#334155", fontweight="bold" if bold else "normal")

ax1.set_yticks(ys)
ax1.set_yticklabels([x[1] for x in order_a], fontsize=6.8)
for tick, (_, _, _, bold) in zip(ax1.get_yticklabels(), order_a):
    if bold:
        tick.set_fontweight("bold")
        tick.set_color(C_TEAL)
ax1.set_xlim(3.71, 4.24)
ax1.set_ylim(-0.6, 8.05)
ax1.set_xlabel("Cross-Entropy NLL (nats ↓)")
ax1.set_title("A. 8-Arm 124.8M Mimi Audio: ID vs. 16k NLL (↓)", fontweight="bold", pad=8)
ax1.scatter([], [], facecolors="white", edgecolors="#0F172A", s=28, lw=1.0, label="MLS Test (ID)")
ax1.scatter([], [], color="#0F172A", s=28, label="16k (22m) NLL")
ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=6.3)

# Panel B: VoiceBank Noisy+2s Vault Clock Ratio
def _vault_ratio(k: str) -> float:
    vb = by_arm[k]["voicebank_ood"]
    c1 = vb["clean_1.0x"]["mean_vault_clock_total"]
    np2 = vb["noisy_pause2s"]["mean_vault_clock_total"]
    if c1 == 0.0:
        return 0.0
    return np2 / c1

bars_b = [
    ("FoX\nDekker", _vault_ratio("fox_dekker_scalar"), C_RED),
    ("RoPE /\nCD-R", _vault_ratio("standard_rope"), C_SLATE),
    ("Helical\ndefault", _vault_ratio("helical_gqa_v21"), "#64748B"),
    ("Decoup.\nEMA+Fgt", _vault_ratio("decoupled_ema_rot_linear_forget"), C_BLUE),
    ("Split-\nEMA2", _vault_ratio("split_ema2_linear_audio"), C_TEAL),
    ("NoPE-\nVault", _vault_ratio("split_ema2_nope_vault_audio"), C_TEAL_LT),
]
xb = np.arange(len(bars_b))
ax2.grid(True, axis="y", linestyle=":", alpha=0.35, zorder=0)
ax2.axhline(1.451, color="#475569", linestyle="--", lw=0.9, zorder=1)
ax2.text(5.45, 1.56, "1.45× raw frames", ha="right", va="bottom", fontsize=6.2, color="#475569")
for xi, (_, val, col) in enumerate(bars_b):
    ax2.bar([xi], [val], width=0.62, color=col, zorder=3)
    ax2.text(xi, val + 0.09, f"{val:.2f}×", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if col in (C_RED, C_TEAL) else "normal", color=col if col in (C_RED, C_TEAL) else "#334155")
ax2.set_xticks(xb)
ax2.set_xticklabels([x[0] for x in bars_b], fontsize=6.4)
ax2.set_ylim(0, 5.2)
ax2.set_yticks([0, 1, 2, 3, 4, 5])
ax2.set_yticklabels(["0×", "1×", "2×", "3×", "4×", "5×"])
ax2.set_title("B. VoiceBank Noisy+2s Vault Clock Ratio", fontweight="bold")
ax2.text(0.5, -0.22, "Split-EMA2: 1.01× net (90.6% pause-tick drop); FoX: 4.60×", transform=ax2.transAxes, ha="center", va="top", fontsize=6.2, color="#334155", fontweight="bold")

# Panel C: T=8k Speaker Resumption (48 Trials)
def _spk(k: str, vm: bool = False):
    key = "speaker_resumption_vault_mscale" if vm else "speaker_resumption"
    d = by_arm[k][key]["T8192"]
    return d["resumption_gain_nats"], d["resumption_gain_se"]

bars_c = [
    ("Helical\ntext-def", *_spk("helical_gqa_v21"), C_SLATE),
    ("Split-\nEMA2", *_spk("split_ema2_linear_audio"), C_BLUE),
    ("Decoup.\nEMA+Fgt", *_spk("decoupled_ema_rot_linear_forget"), "#60A5FA"),
    ("FoX\nDekker", *_spk("fox_dekker_scalar"), C_ORANGE),
    ("NoPE-V\n(raw)", *_spk("split_ema2_nope_vault_audio", False), C_TEAL),
    ("NoPE-V\n(+vm)", *_spk("split_ema2_nope_vault_audio", True), "#0D9488"),
]
xc = np.arange(len(bars_c))
ax3.grid(True, axis="y", linestyle=":", alpha=0.35, zorder=0)
ax3.axhline(0.0, color="#334155", lw=0.8, zorder=1)
for xi, (_, g, se, col) in enumerate(bars_c):
    ax3.bar([xi], [g], width=0.62, color=col, zorder=3)
    ax3.errorbar([xi], [g], yerr=[se], color="#1E293B", capsize=2.5, lw=0.9, zorder=4)
    yv = g + se + 0.00012 if g >= 0 else g - se - 0.00012
    va = "bottom" if g >= 0 else "top"
    ax3.text(xi, yv, f"{g:+.4f}", ha="center", va=va, fontsize=6.1, fontweight="bold" if col in (C_ORANGE, C_TEAL, "#0D9488") else "normal", color="#0F172A")

ax3.set_xticks(xc)
ax3.set_xticklabels([x[0] for x in bars_c], fontsize=6.4)
ax3.set_ylim(-0.0005, 0.0039)
ax3.set_yticks([0.0, 0.001, 0.002, 0.003])
ax3.set_yticklabels(["+0.000", "+0.001", "+0.002", "+0.003"])
ax3.set_title("C. T=8k Speaker Resumption (48 Trials)", fontweight="bold")
ax3.text(0.5, -0.22, "NoPE-Vault hk=0: 20–23× gain (77% raw / 71% +vm)", transform=ax3.transAxes, ha="center", va="top", fontsize=6.2, color=C_TEAL, fontweight="bold")

fig.savefig(OUT_PDF, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")
