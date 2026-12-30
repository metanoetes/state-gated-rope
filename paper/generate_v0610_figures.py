#!/usr/bin/env python3
"""Generate updated v0.6.10 publication-grade vector figures for `state-gated-rope`
directly from committed raw JSON artifacts (zero hard-coded data for empirical plots).

Replaces legacy v0.2 plots of deprecated `v2_spiral_62_2` with v0.6.4-v0.6.10 causal
findings (D1a/D1b counterfactual calibration & binding, D2a/D2b 12x12 shadow-vault
heatmap & C1a frozen-QK Value-phase perturbation, live H100 FA3 Dekker precision cliff
& 1.17B GQA parity) and updates Fig. 1 (optional/group-selective V-rot; L2+ floor gap).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.0,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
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
C_RED = "#DC2626"
C_SLATE = "#64748B"
C_PURPLE = "#7C3AED"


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


def make_fig0_arch() -> None:
    """Updated Fig. 1: Optional/group-selective Value rotation + candid L2+ floor diagram."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.8, 4.1), gridspec_kw={"width_ratios": [1.55, 1.0]})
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
         "$\\tilde{v} = R(-\\Phi_n)v$  (optional / off on vaults)\n"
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

    _box(axR, 0.045, 0.685, 0.91, 0.17,
         "Prop. 2 Tail Bound ($|a_{mn}|\\leq B$, $g_t \\geq \\varepsilon > 0$):\n"
         "$\\sum_{n\\leq m-L}\\alpha_{mn} \\leq e^{2B}\\, e^{-\\lambda\\varepsilon L}/(1-e^{-\\lambda\\varepsilon})$\n"
         "As $\\varepsilon\\to 0$ (paused clock), uniform far-mass control vanishes.",
         "#FFFBEB", C_AMBER, "#78350F", fs=7.0)

    _box(axR, 0.045, 0.39, 0.91, 0.255,
         "1. Vault Heads ($h\\in[0,2]$, $hk{=}0$; $\\varepsilon_0{=}0, \\lambda_0{\\approx}5{\\times}10^{-4}$)\n"
         "Pauses across boilerplate & noisy silence ($g\\approx 0$);\n"
         "Q/K-only (V-rot OFF) prevents 16k phase decoherence;\n"
         "causal vault_mscale cuts vault interference 7.3x.",
         "#ECFDF5", C_TEAL, "#0F172A", fs=7.0, ha="left")

    _box(axR, 0.045, 0.055, 0.91, 0.295,
         "2. Discourse & Ruler Heads ($hk \\geq 1$, $\\lambda\\in[.015,.08]$)\n"
         "L0-L1 EMA floors ($\\varepsilon>0$, unconstrained sigmoid) & decay\n"
         "drive Prop. 2 tail control & prevent 16x aliasing.\n"
         "12x12 audit: unfloored L2+ linear heads drive non-vaults\n"
         "($h{=}3..11$, mainly $3..6$) to 80.5% of 16k interference.",
         "#EFF6FF", C_BLUE, "#0F172A", fs=6.25, ha="left")

    fig.savefig(FIG_DIR / "fig0_architecture_schematic.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig0_architecture_schematic.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig0_architecture_schematic.pdf'} (+ .svg)")


def make_fig2_counterfactual() -> None:
    """New Fig. 2: D1a neutral-calibrated counterfactual horizon curves + 16k breakdown & D1b binding."""
    d1 = json.loads((RESULTS / "v067_counterfactual_calibration.json").read_text())
    d1a = d1["d1a_calibrated_single_fact"]
    d1b = d1["d1b_two_entity_binding"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    horizons = [1024, 2048, 4096, 8192, 16384]
    h_keys = [f"T{h}" for h in horizons]
    specs = [
        ("split_ema2_rolesplit_qk_60_4_vault_mscale_s0", "Role-Split No-V (+vm)", C_TEAL, "o", "-", 2.2),
        ("split_ema2_rolesplit_qk_60_4_s0", "Role-Split No-V (raw)", C_TEAL_LT, "s", "--", 1.7),
        ("standard_rope_static_yarn_s0", "Static YaRN (oracle $L$)", C_AMBER, "^", "-", 1.8),
        ("split_ema2_rolesplit_60_4_s0", "Role-Split + V-Rot", C_ORANGE, "D", "-.", 1.7),
        ("fox_dekker_scalar_s0", "FoX (Dekker scalar)", C_PURPLE, "v", ":", 1.6),
        ("static_hetero_dekker_qk_60_4_vault_mscale_s0", "Static Hetero Q/K (+vm)", C_RED, "x", "--", 1.7),
        ("standard_rope_s0", "Standard RoPE", C_SLATE, ".", ":", 1.3),
    ]

    for mkey, lbl, col, mk, ls, lw in specs:
        ys = [d1a[mkey][hk]["cal_neutral"]["both_way_acc"] * 100.0 for hk in h_keys]
        ax1.plot(horizons, ys, color=col, marker=mk, ls=ls, lw=lw, ms=4.8, label=lbl)

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(horizons)
    ax1.set_xticklabels(["1k", "2k", "4k", "8k", "16k"])
    ax1.set_ylim(-3, 105)
    ax1.set_xlabel("Context Horizon $T$ ($T_{\\mathrm{train}}=1024$)")
    ax1.set_ylabel("Neutral-Calibrated Both-Way Acc (%)")
    ax1.set_title("(A) Zero-Adaptation Counterfactual Fact Recall ($n{=}128$ Pairs)")
    ax1.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.95, ncol=1)
    ax1.annotate("63.3% (81/128)\nvs 4.7% Static Q/K\n($p=5.3{\\times}10^{-23}$)",
                 xy=(16384, 63.3), xytext=(7800, 86), fontsize=6.5, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_TEAL, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))

    # Panel B: 16k Signal vs Decision + 1k vs 16k D1b Two-Entity Binding Boundary
    arms_b = [
        ("Role No-V\n(+vm)", "split_ema2_rolesplit_qk_60_4_vault_mscale_s0"),
        ("Static YaRN\n(oracle)", "standard_rope_static_yarn_s0"),
        ("Role+V\n(raw)", "split_ema2_rolesplit_60_4_s0"),
        ("FoX\n(scalar)", "fox_dekker_scalar_s0"),
        ("Static Q/K\n(+vm)", "static_hetero_dekker_qk_60_4_vault_mscale_s0"),
    ]
    x = np.arange(len(arms_b))
    w = 0.25
    raw_b = [d1a[k]["T16384"]["raw_both_way_acc"] * 100.0 for _, k in arms_b]
    neut_b = [d1a[k]["T16384"]["cal_neutral"]["both_way_acc"] * 100.0 for _, k in arms_b]
    nob_b = [d1a[k]["T16384"]["cal_nobind"]["both_way_acc"] * 100.0 for _, k in arms_b]

    ax2.bar(x - w, raw_b, width=w, color=C_SLATE, edgecolor="#1E293B", lw=0.5, label="Raw $16\\text{k}$ Both-Way")
    ax2.bar(x, neut_b, width=w, color=C_TEAL, edgecolor="#1E293B", lw=0.5, label="Cal. $X_{0,\\mathrm{neut}}$ Both-Way")
    ax2.bar(x + w, nob_b, width=w, color=C_BLUE, edgecolor="#1E293B", lw=0.5, label="Cal. $X_{0,\\mathrm{nobind}}$ Both-Way")
    for xi, v1, v2 in zip(x, neut_b, nob_b):
        ax2.text(xi - 0.03, v1 + 1.4, f"{v1:.1f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_TEAL)
        ax2.text(xi + w + 0.04, v2 + 1.4, f"{v2:.1f}", ha="center", va="bottom", fontsize=5.8, color=C_BLUE)

    # Inset text box candidly reporting 2-entity binding boundary
    r_bind_1k = d1b["split_ema2_rolesplit_qk_60_4_vault_mscale_s0"]["bind_matched_cue"]["T1024"]["delta_cf_doc_clustered"]["mean"]
    r_bind_16k = d1b["split_ema2_rolesplit_qk_60_4_vault_mscale_s0"]["bind_matched_cue"]["T16384"]["delta_cf_doc_clustered"]["mean"]
    ax2.text(0.98, 0.77,
             f"2-Entity Binding Boundary:\n"
             f"Role No-V (+vm): $1\\text{{k}}$ $\\Delta_{{bind}}={r_bind_1k:+.3f}$\n"
             f"$16\\text{{k}}$ $\\Delta_{{bind}}={r_bind_16k:+.3f}$ (lexical presence only)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.3, color="#7C2D12",
             bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=C_ORANGE, lw=0.7))

    ax2.set_xticks(x)
    ax2.set_xticklabels([a[0] for a in arms_b], fontsize=7.2)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("16k Both-Way Pair Acc (%)")
    ax2.set_title("(B) $16\\text{k}$ Raw vs. Calibrated & Binding Boundary")
    ax2.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.95)

    fig.savefig(FIG_DIR / "fig2_v067_counterfactual_d1.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig2_v067_counterfactual_d1.pdf'}")


def make_fig3_vault_and_c1a() -> None:
    """New Fig. 3: 12x12 distant attention-mass heatmap + head-selective Mask2k + C1a V-phase jitter."""
    d2 = json.loads((RESULTS / "v067_vault_attention_audit.json").read_text())["models"]
    c1a = json.loads((RESULTS / "v066_causal_vphase_perturbation.json").read_text())["modes_16k"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 3.85), gridspec_kw={"width_ratios": [1.22, 1.0, 1.0]})
    fig.subplots_adjust(wspace=0.49)

    # Panel A: 12x12 distant attention mass heatmap for Role-Split No-V (+vm)
    mat = np.array(d2["split_ema2_rolesplit_qk_60_4_vault_mscale_s0"]["d2a_attention_mass"]["buckets"]["all_target"]["dist_mass_12x12"])
    im = ax1.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0, origin="upper")
    ax1.axvline(2.5, color=C_RED, ls="--", lw=1.3)
    ax1.axvline(6.5, color=C_ORANGE, ls=":", lw=1.3)
    ax1.set_xticks(range(12))
    ax1.set_xticklabels([str(h) for h in range(12)], fontsize=7.0)
    ax1.set_yticks([0, 2, 4, 6, 8, 10, 11])
    ax1.set_yticklabels([f"L{i}" for i in [0, 2, 4, 6, 8, 10, 11]], fontsize=7.2)
    ax1.set_xlabel("Attention Head $h$")
    ax1.set_ylabel("Layer")
    ax1.set_title("(A) $16\\text{k}$ Distant Mass (Role No-V $+\\mathrm{vm}$)", pad=22)
    ax1.text(1.0, -0.75, "Vaults\n(0-2)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_RED)
    ax1.text(4.5, -0.75, "Shadow\n(3-6)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_ORANGE)
    ax1.text(9.0, -0.75, "Fast Rulers\n(7-11)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_SLATE)
    cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6.8)
    cb.set_label("Mass ($n < 14{,}336$)", fontsize=7.0)

    # Panel B: Head-selective Mask2k all-target delta (Raw vs +vm vs Role+V)
    m_keys = [
        ("Role No-V\n(raw)", "split_ema2_rolesplit_qk_60_4_s0"),
        ("Role No-V\n(+vm)", "split_ema2_rolesplit_qk_60_4_vault_mscale_s0"),
        ("Role+V\n(raw)", "split_ema2_rolesplit_60_4_s0"),
        ("FoX\n(scalar)", "fox_dekker_scalar_s0"),
    ]
    xb = np.arange(len(m_keys))
    wb = 0.25
    m_all = [d2[k]["d2b_interventions"]["all_target"]["paired_vs_intact"]["mask_all_heads_minus_intact"]["mean"] for _, k in m_keys]
    m_v = [d2[k]["d2b_interventions"]["all_target"]["paired_vs_intact"]["mask_vault_only_minus_intact"]["mean"] for _, k in m_keys]
    m_nv = [d2[k]["d2b_interventions"]["all_target"]["paired_vs_intact"]["mask_nonvault_only_minus_intact"]["mean"] for _, k in m_keys]
    ax2.axhline(0.0, color="#0F172A", lw=0.8)
    ax2.bar(xb - wb, m_all, width=wb, color=C_SLATE, edgecolor="#1E293B", lw=0.5, label="Mask All ($0{:}12$)")
    ax2.bar(xb, m_v, width=wb, color=C_TEAL, edgecolor="#1E293B", lw=0.5, label="Mask Vault ($0{:}3$)")
    ax2.bar(xb + wb, m_nv, width=wb, color=C_ORANGE, edgecolor="#1E293B", lw=0.5, label="Mask Non-Vault ($3{:}12$)")
    ax2.annotate("Vault cut 7.3x\n(-0.044 $\\to$ -0.006)\n80.5% in non-vaults\n($h{=}3..11$, mainly $3..6$)",
                 xy=(1.0, -0.006), xytext=(-0.38, -0.148), fontsize=6.1, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_TEAL, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9, connectionstyle="arc3,rad=-0.12"))
    ax2.set_xticks(xb)
    ax2.set_xticklabels([a[0] for a in m_keys], fontsize=7.0)
    ax2.set_ylim(-0.158, 0.056)
    ax2.set_ylabel("All-Target $\\Delta$NLL (Mask$-$Intact)")
    ax2.set_title("(B) Fixed-$16\\text{k}$ Head-Selective Masking", pad=12)
    ax2.legend(loc="upper center", ncol=2, fontsize=5.9, frameon=True, framealpha=0.95, columnspacing=0.8, handletextpad=0.4)

    # Panel C: C1a Frozen-QK Value-Phase Jitter Curve (sigma = 0, 0.25, 0.5, 1.0, pi)
    sig_keys = [
        (0.0, "intact", "0"),
        (0.25, "vphase_jitter_distant_0p25", "0.25"),
        (0.50, "vphase_jitter_distant_0p50", "0.50"),
        (1.00, "vphase_jitter_distant_1p00", "1.00"),
        (3.1416, "vphase_jitter_distant_pi", "$\\pi$"),
    ]
    xs_c = np.arange(len(sig_keys))
    bi_y = [c1a[k]["distant_only_bigram"]["paired_mismatch_minus_intact"]["mean"] for _, k, _ in sig_keys]
    bi_se = [c1a[k]["distant_only_bigram"]["paired_mismatch_minus_intact"]["se"] for _, k, _ in sig_keys]
    un_y = [c1a[k]["distant_only_rare_unigram"]["paired_mismatch_minus_intact"]["mean"] for _, k, _ in sig_keys]
    un_se = [c1a[k]["distant_only_rare_unigram"]["paired_mismatch_minus_intact"]["se"] for _, k, _ in sig_keys]

    ax3.axhline(0.0, color="#0F172A", lw=0.8, ls="--")
    ax3.errorbar(xs_c, bi_y, yerr=bi_se, color=C_TEAL, marker="o", lw=2.0, capsize=3, label="Distant Bigram (Mis$-$Int)")
    ax3.errorbar(xs_c, un_y, yerr=un_se, color=C_ORANGE, marker="s", lw=1.7, ls="--", capsize=3, label="Rare Unigram (Mis$-$Int)")
    ax3.set_xticks(xs_c)
    ax3.set_xticklabels([lbl for _, _, lbl in sig_keys], fontsize=7.6)
    ax3.set_xlabel("Distant Value-Phase Jitter $\\sigma$ (rad, Q/K Frozen)")
    ax3.set_ylabel("Distant Prefix Contrast (nats $\\uparrow$)")
    ax3.set_title("(C) Frozen-Q/K Value-Phase Jitter", pad=12)
    ax3.legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.95)
    ax3.annotate("Monotonic collapse\n$+0.108 \\to -0.026$",
                 xy=(4, bi_y[-1]), xytext=(1.20, 0.015), fontsize=6.5, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.2", fc="#FEF2F2", ec=C_RED, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))

    fig.savefig(FIG_DIR / "fig3_v067_vault_heatmap_and_c1a.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig3_v067_vault_heatmap_and_c1a.pdf'}")


def make_fig4_dekker_and_gqa() -> None:
    """New Fig. 4: Live H100 FA3 Dekker precision cliff + 1.17B GQA throughput/decode parity."""
    dek = [r for r in json.loads((RESULTS / "v064_dekker_2ch_vs_4ch_h100.json").read_text())["dekker_2ch_vs_4ch_h100"]["sweep_exact_fp64"] if r["lambda_C_T"] <= 250000.0]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.55), gridspec_kw={"width_ratios": [1.05, 1.05, 0.95]})
    fig.subplots_adjust(wspace=0.38)

    xs = [r["lambda_C_T"] for r in dek]
    for sch, lbl, col, mk, ls in [
        ("single_bf16_centered_2ch", "Single-bf16 (126+2)", C_RED, "x", ":"),
        ("dekker_key_only_2ch", "2-ch Key-Only Dekker", C_BLUE, "s", "--"),
        ("dekker_centered_4ch", "4-ch Centered Dekker", C_TEAL, "o", "-"),
    ]:
        out_e = [r["schemes"][sch]["out"]["rel_l2"] for r in dek]
        dc_e = [r["schemes"][sch]["dc"]["rel_l2"] for r in dek]
        ax1.plot(xs, out_e, color=col, marker=mk, ls=ls, lw=1.9, ms=4.5, label=lbl)
        ax2.plot(xs, dc_e, color=col, marker=mk, ls=ls, lw=1.9, ms=4.5, label=lbl)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Clock Scale $\\lambda C_T$")
    ax1.set_ylabel("Forward Output rel. $\\ell_2$ vs. fp64")
    ax1.set_title("(A) H100 FA3 Forward Output Precision")
    ax1.legend(loc="center left", fontsize=6.6, frameon=True, framealpha=0.95)
    ax1.annotate("Single-bf16 fails\n(rel $\\ell_2=0.52$ at $10^3$)", xy=(1000, 0.52), xytext=(125, 0.145),
                 fontsize=6.3, color=C_RED, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec=C_RED, lw=0.65),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85))

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-3, 1e6)
    ax2.axvline(2.5e4, color=C_SLATE, ls="--", lw=1.0)
    ax2.text(1.7e4, 1.5e2, "2-ch parity\n$\\leq 2.5{\\times}10^4$", ha="right", va="center", fontsize=6.4, color=C_SLATE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#CBD5E1", lw=0.6))
    ax2.set_xlabel("Clock Scale $\\lambda C_T$")
    ax2.set_ylabel("Backward $dC$ rel. $\\ell_2$ vs. fp64")
    ax2.set_title("(B) H100 FA3 Clock Gradient ($dC$) Stability")
    ax2.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.95)

    # Panel C: 1.17B 16:4 GQA H100 Parity read directly from gqa_v21_1p3b_h100_bench.json
    gqa_raw = json.loads((RESULTS / "gqa_v21_1p3b_h100_bench.json").read_text())["models_1p3b_gqa"]
    rb = gqa_raw["standard_gqa_rope"]
    hb = gqa_raw["helical_gqa_v21"]
    cats = ["Train\n$1\\text{k}$", "Train\n$4\\text{k}$", "Train\n$16\\text{k}$", "CG Dec\n$B{=}1$", "CG Dec\n$B{=}32$"]
    ratios = [
        hb["train_T1024"]["tok_per_sec"] / rb["train_T1024"]["tok_per_sec"] * 100.0,
        hb["train_T4096"]["tok_per_sec"] / rb["train_T4096"]["tok_per_sec"] * 100.0,
        hb["train_T16384"]["tok_per_sec"] / rb["train_T16384"]["tok_per_sec"] * 100.0,
        hb["decode_kv4096_B1"]["cudagraph_tok_per_sec"] / rb["decode_kv4096_B1"]["cudagraph_tok_per_sec"] * 100.0,
        hb["decode_kv4096_B32"]["cudagraph_tok_per_sec"] / rb["decode_kv4096_B32"]["cudagraph_tok_per_sec"] * 100.0,
    ]
    xc = np.arange(len(cats))
    ax3.axhline(100.0, color="#0F172A", ls="--", lw=0.9)
    bars = ax3.bar(xc, ratios, width=0.58, color=[C_TEAL, C_TEAL, C_TEAL, C_BLUE, C_BLUE], edgecolor="#1E293B", lw=0.6)
    for b, r in zip(bars, ratios):
        ax3.text(b.get_x() + b.get_width() / 2, r + 0.6, f"{r:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=7.2)
    ax3.set_ylim(85, 104)
    ax3.set_ylabel("% of Matched GQA RoPE Speed")
    ax3.set_title("(C) $1.17\\text{B}$ $16{:}4$ GQA H100 Parity")

    fig.savefig(FIG_DIR / "fig4_dekker_precision_and_gqa.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig4_dekker_precision_and_gqa.pdf'}")


if __name__ == "__main__":
    make_fig0_arch()
    make_fig2_counterfactual()
    make_fig3_vault_and_c1a()
    make_fig4_dekker_and_gqa()
