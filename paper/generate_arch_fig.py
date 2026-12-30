#!/usr/bin/env python3
"""Generate Figure 1 (paper/figures/fig0_architecture_schematic.pdf) for paper/main.tex."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_PDF = Path(__file__).resolve().parent / "figures" / "fig0_architecture_schematic.pdf"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_TEAL = "#0F766E"
C_TEAL_LT = "#14B8A6"
C_ORANGE = "#EA580C"
C_BLUE = "#0284C7"
C_AMBER = "#D97706"


def _box(ax, x, y, w, h, text, fc, ec="#334155", tc="#0F172A", fs=7.4, bold=False, lw=1.1, ha="center"):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(rect)
    tx = x + w / 2 if ha == "center" else x + 0.025
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.22)


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.15, ls="-"):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=color, lw=lw, ls=ls),
    )


def main() -> None:
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.8, 4.15), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.subplots_adjust(wspace=0.06)
    for ax in (axL, axR):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # Panel A frame
    axL.add_patch(patches.FancyBboxPatch((0.01, 0.02), 0.98, 0.95, boxstyle="round,pad=0.01,rounding_size=0.02",
                                         facecolor="#FAFBFC", edgecolor="#CBD5E1", lw=0.9))
    axL.text(0.035, 0.935, "A. Helical State-Gated RoPE in Unmodified FlashAttention-3", fontsize=9.4, fontweight="bold", color="#0F172A")
    axL.text(0.035, 0.892, "Single-pass Triton ops around stock is_causal=True SDPA (write-once KV cache)", fontsize=7.1, color="#475569")

    _box(axL, 0.035, 0.44, 0.13, 0.18, "Input $x_t$\n$(B, T, d)$", "#FFFFFF", "#475569", fs=7.8, bold=True)
    _box(axL, 0.215, 0.62, 0.30, 0.23,
         "Causal Semantic Clock\nL0-L1: EMA cosine novelty $g_t$\nL2+: $O(1)$ linear gate $g_t$\n$C_{m,h} = \\sum_{t\\leq m} g_{t,h}$ (fp32)",
         "#ECFDF5", C_TEAL, "#0F172A", fs=7.2)
    _box(axL, 0.21, 0.29, 0.31, 0.20,
         "Compact QKV Projection\n$Q[0{:}D{-}4],\\, K[0{:}D{-}4],\\, V[0{:}D]$\nZero dead weights; fused $W_{qkvu}$",
         "#FFFFFF", "#475569", "#0F172A", fs=6.4)
    _box(axL, 0.565, 0.38, 0.40, 0.37,
         "Triton Fused Rotary + 14-Bit Dekker\n"
         "$\\tilde{q} = [\\sqrt{\\frac{D}{D{-}4}} R(\\Phi_m)q,\\, -z_{\\mathrm{hi}}, s, -z_{\\mathrm{lo}}, s]$\n"
         "$\\tilde{k} = [R(\\Phi_n)k,\\; s, +z_{\\mathrm{hi}}, s, +z_{\\mathrm{lo}}]$\n"
         "$\\tilde{v} = R(-\\Phi_n)v$  (optional; off in Q/K-only)\n"
         "$\\langle\\tilde{q}_m,\\tilde{k}_n\\rangle/\\sqrt{D} = a_{mn} - \\lambda_h(C_m - C_n)$",
         "#F0FDFA", C_TEAL_LT, "#0F172A", fs=6.9)

    _box(axL, 0.035, 0.065, 0.35, 0.17,
         "Unmodified FlashAttention-3\nSDPA($\\tilde{q},\\tilde{k},\\tilde{v}$, is_causal=True)\nWrite-once KV cache $(\\tilde{k}_n, \\tilde{v}_n)$",
         "#0F172A", "#0F172A", "#FFFFFF", fs=7.3, bold=True)
    _box(axL, 0.43, 0.065, 0.31, 0.17,
         "Optional Output Un-Rotation\nQ/K-only (16k best): identity\n+V mode: $o_m = R(+\\Phi_m)\\sum \\alpha_{mn}\\tilde{v}_n$",
         "#FFF7ED", C_ORANGE, "#0F172A", fs=6.9)
    _box(axL, 0.785, 0.065, 0.18, 0.17,
         "$W_O$ Output\nDamped Helix\n$e^{(-\\lambda+i\\theta)\\Delta C}$",
         "#FFFFFF", "#475569", "#0F172A", fs=7.2, bold=True)

    _arrow(axL, 0.165, 0.56, 0.215, 0.71, C_TEAL)
    _arrow(axL, 0.165, 0.49, 0.215, 0.40, "#334155")
    _arrow(axL, 0.515, 0.71, 0.565, 0.62, C_TEAL)
    _arrow(axL, 0.515, 0.40, 0.565, 0.48, "#334155")
    axL.plot([0.765, 0.765, 0.21, 0.21], [0.38, 0.265, 0.265, 0.245], color="#334155", lw=1.15)
    _arrow(axL, 0.21, 0.26, 0.21, 0.235, "#334155")
    _arrow(axL, 0.385, 0.15, 0.43, 0.15, "#334155")
    _arrow(axL, 0.74, 0.15, 0.785, 0.15, C_TEAL)

    # Panel B frame
    axR.add_patch(patches.FancyBboxPatch((0.01, 0.02), 0.98, 0.95, boxstyle="round,pad=0.01,rounding_size=0.02",
                                         facecolor="#FAFBFC", edgecolor="#CBD5E1", lw=0.9))
    axR.text(0.04, 0.935, "B. Far-Mass vs. Pause Tension (Prop. 2)", fontsize=9.6, fontweight="bold", color="#0F172A")
    axR.text(0.04, 0.892, "Role-split head specialization inside every layer", fontsize=7.5, color="#475569")

    _box(axR, 0.045, 0.675, 0.91, 0.185,
         "Prop. 2 Tail Bound ($|a_{mn}|\\leq B$, $g_t \\in [\\varepsilon, 1]$):\n"
         "$\\sum_{n\\leq m-L}\\alpha_{mn} \\lesssim e^{2B} e^{-\\lambda\\varepsilon L}\\frac{1-e^{-\\lambda}}{1-e^{-\\lambda\\varepsilon}}$  ($m\\gg\\lambda^{-1}$)\n"
         "As $\\varepsilon\\to 0$ (paused clock), uniform far-mass control vanishes.",
         "#FFFBEB", C_AMBER, "#78350F", fs=6.8)

    _box(axR, 0.045, 0.38, 0.91, 0.26,
         "1. Vault Heads ($h\\in\\{0,1,2\\}$, $hk{=}0$; $\\varepsilon_0{=}0, \\lambda_0{\\approx}5{\\times}10^{-4}$)\n"
         "Pauses across boilerplate & noisy silence ($g\\approx 0$);\n"
         "Q/K-only (V-rot OFF) prevents 16k phase decoherence;\n"
         "causal vault_mscale cuts unfloored vault interference 7.3x.",
         "#ECFDF5", C_TEAL, "#0F172A", fs=6.8, ha="left")

    _box(axR, 0.045, 0.05, 0.91, 0.295,
         "2. Discourse & Ruler Heads ($h\\geq 3$, $hk\\geq 1$)\n"
         "Unfloored L2+ linear heads drift into shadow vaults\n"
         "($h{=}3..6$, driving 80.5% of fixed-16k interference).\n"
         "Structural L0-L11 floors ($\\varepsilon_{\\min}, \\lambda_{\\min} > 0$) cut\n"
         "non-vault 16k mass 148x (0.164 $\\to$ 0.0011).",
         "#EFF6FF", C_BLUE, "#0F172A", fs=6.4, ha="left")

    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
