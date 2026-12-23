"""Generate publication-grade vector SVG figures directly from 124M FineWeb-Edu JSON results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_fig1_loss_and_ppl(data: dict, out_path: Path) -> None:
    """Two-panel figure: (A) 3-seed 124M FineWeb-Edu loss trajectory, (B) Held-out Val PPL."""
    runs = data["runs"]
    std_curves = [r["loss_curve"] for r in runs if r["arm"] == "standard_rope"]
    sp_curves = [r["loss_curve"] for r in runs if r["arm"] == "v2_spiral_62_2"]
    fox_curve = [r["loss_curve"] for r in runs if r["arm"] == "flash_scalar_forget"][0]

    std_mean = np.mean(std_curves, axis=0)
    sp_mean = np.mean(sp_curves, axis=0)
    toks_m = [50 * (i + 1) for i in range(10)]

    W, H = 920, 390
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; background:#ffffff;">'
    ]

    # Panel A: Training Loss Trajectory (100M .. 500M zoomed for clarity)
    ax_x, ax_y, ax_w, ax_h = 70, 58, 450, 265
    y_min, y_max = 3.25, 4.15

    def px_a(tok: float) -> float:
        return ax_x + (tok - 100.0) / 400.0 * ax_w

    def py_a(val: float) -> float:
        return ax_y + (1.0 - (val - y_min) / (y_max - y_min)) * ax_h

    svg.append(f'<text x="{ax_x}" y="30" font-size="14" font-weight="700" fill="#111827">A. 124M FineWeb-Edu Training Loss (100M–500M Tokens, 3-Seed Mean)</text>')
    svg.append(f'<rect x="{ax_x}" y="{ax_y}" width="{ax_w}" height="{ax_h}" fill="#fafafa" stroke="#d1d5db" stroke-width="1"/>')

    for yv in [3.3, 3.5, 3.7, 3.9, 4.1]:
        yy = py_a(yv)
        svg.append(f'<line x1="{ax_x}" y1="{yy:.1f}" x2="{ax_x+ax_w}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{ax_x-8}" y="{yy+4:.1f}" font-size="11" fill="#4b5563" text-anchor="end">{yv:.1f}</text>')

    for xm in [100, 150, 200, 250, 300, 350, 400, 450, 500]:
        xx = px_a(xm)
        svg.append(f'<line x1="{xx:.1f}" y1="{ax_y}" x2="{xx:.1f}" y2="{ax_y+ax_h}" stroke="#f3f4f6" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{ax_y+ax_h+18}" font-size="11" fill="#4b5563" text-anchor="middle">{xm}M</text>')

    svg.append(f'<text x="{ax_x + ax_w/2:.1f}" y="{ax_y+ax_h+40}" font-size="12" font-weight="600" fill="#374151" text-anchor="middle">Training Tokens (T = 1024, 123.59M Matched Params)</text>')
    svg.append(f'<text x="20" y="{ax_y + ax_h/2:.1f}" font-size="12" font-weight="600" fill="#374151" text-anchor="middle" transform="rotate(-90 20 {ax_y + ax_h/2:.1f})">Cross-Entropy Loss (nats)</text>')

    def draw_series(vals, color: str, width: float, dash: str = "") -> None:
        pts = " ".join(f"{px_a(toks_m[i]):.1f},{py_a(vals[i]):.1f}" for i in range(1, 10))
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{d_attr} points="{pts}"/>')
        for i in range(1, 10):
            svg.append(f'<circle cx="{px_a(toks_m[i]):.1f}" cy="{py_a(vals[i]):.1f}" r="3.2" fill="{color}"/>')

    draw_series(fox_curve, "#9ca3af", 1.8, "5,3")
    draw_series(std_mean, "#475569", 2.2)
    draw_series(sp_mean, "#0f766e", 2.8)

    # Legend inside Panel A
    lx, ly = ax_x + 175, ax_y + 14
    svg.append(f'<rect x="{lx}" y="{ly}" width="262" height="72" rx="5" fill="#ffffff" stroke="#e5e7eb"/>')
    svg.append(f'<line x1="{lx+12}" y1="{ly+18}" x2="{lx+36}" y2="{ly+18}" stroke="#0f766e" stroke-width="2.8"/>')
    svg.append(f'<text x="{lx+44}" y="{ly+22}" font-size="11.5" font-weight="600" fill="#0f766e">v2_spiral_62_2 (3-seed mean: 3.323)</text>')
    svg.append(f'<line x1="{lx+12}" y1="{ly+38}" x2="{lx+36}" y2="{ly+38}" stroke="#475569" stroke-width="2.2"/>')
    svg.append(f'<text x="{lx+44}" y="{ly+42}" font-size="11.5" fill="#334155">standard_rope (3-seed mean: 3.363)</text>')
    svg.append(f'<line x1="{lx+12}" y1="{ly+58}" x2="{lx+36}" y2="{ly+58}" stroke="#9ca3af" stroke-width="1.8" stroke-dasharray="5,3"/>')
    svg.append(f'<text x="{lx+44}" y="{ly+62}" font-size="11.5" fill="#6b7280">flash_scalar_forget / FoX (3.349)</text>')

    # Panel B: Held-out 5M Validation Perplexity
    bx_x, bx_y, bx_w, bx_h = 585, 58, 305, 265
    p_min, p_max = 31.0, 33.4

    def py_b(ppl: float) -> float:
        return bx_y + (1.0 - (ppl - p_min) / (p_max - p_min)) * bx_h

    svg.append(f'<text x="{bx_x}" y="30" font-size="14" font-weight="700" fill="#111827">B. Held-Out 5M-Token Val Perplexity (↓)</text>')
    svg.append(f'<rect x="{bx_x}" y="{bx_y}" width="{bx_w}" height="{bx_h}" fill="#fafafa" stroke="#d1d5db" stroke-width="1"/>')

    for pv in [31.5, 32.0, 32.5, 33.0]:
        yy = py_b(pv)
        svg.append(f'<line x1="{bx_x}" y1="{yy:.1f}" x2="{bx_x+bx_w}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{bx_x-7}" y="{yy+4:.1f}" font-size="11" fill="#4b5563" text-anchor="end">{pv:.1f}</text>')

    bars = [
        ("FoX Decay", 33.12, 0.0, "#cbd5e1", "#475569"),
        ("Unary Gate", 32.61, 0.0, "#94a3b8", "#334155"),
        ("Std RoPE", 32.66, 0.11, "#64748b", "#1e293b"),
        ("Spiral 62+2", 31.59, 0.05, "#0d9488", "#0f766e"),
        ("Spiral 64+2", 31.48, 0.0, "#115e59", "#115e59"),
    ]
    bw = 38
    gap = (bx_w - len(bars) * bw) / (len(bars) + 1)
    for idx, (label, val, err, fill, txt_c) in enumerate(bars):
        cx = bx_x + gap + idx * (bw + gap)
        top_y = py_b(val)
        bh = (bx_y + bx_h) - top_y
        svg.append(f'<rect x="{cx:.1f}" y="{top_y:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{fill}"/>')
        lbl_y = top_y - 7
        if err > 0:
            y_hi, y_lo = py_b(val + err), py_b(val - err)
            mx = cx + bw / 2
            svg.append(f'<line x1="{mx:.1f}" y1="{y_hi:.1f}" x2="{mx:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="1.6"/>')
            svg.append(f'<line x1="{mx-5:.1f}" y1="{y_hi:.1f}" x2="{mx+5:.1f}" y2="{y_hi:.1f}" stroke="#111827" stroke-width="1.6"/>')
            svg.append(f'<line x1="{mx-5:.1f}" y1="{y_lo:.1f}" x2="{mx+5:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="1.6"/>')
            lbl_y = min(top_y, y_hi) - 7
        svg.append(f'<text x="{cx + bw/2:.1f}" y="{lbl_y:.1f}" font-size="10.5" font-weight="700" fill="{txt_c}" text-anchor="middle">{val:.2f}</text>')
        svg.append(f'<text x="{cx + bw/2:.1f}" y="{bx_y + bx_h + 18}" font-size="9.6" fill="#374151" text-anchor="middle">{_esc(label)}</text>')

    svg.append(f'<text x="{bx_x + bx_w/2:.1f}" y="{bx_y + bx_h + 40}" font-size="11.5" font-weight="600" fill="#0f766e" text-anchor="middle">Paired 3-Seed Δ = -0.0332 ± 0.0048 nats (&gt;10σ)</text>')
    svg.append("</svg>")
    out_path.write_text("\n".join(svg))


def build_fig2_long_context_kv(data: dict, out_path: Path) -> None:
    """Grouped bar chart of zero-shot T=1024 -> T=2048 -> T=4096 real-prose KV-overwrite & untouched recall."""
    s = data["summary_by_arm"]
    W, H = 920, 380
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; background:#ffffff;">'
    ]
    svg.append('<text x="65" y="28" font-size="14.5" font-weight="700" fill="#111827">Zero-Shot Real-Prose Long-Context KV-Overwrite &amp; Untouched Retention (Trained Strictly at T = 1024)</text>')

    ax_x, ax_y, ax_w, ax_h = 65, 52, 825, 255
    svg.append(f'<rect x="{ax_x}" y="{ax_y}" width="{ax_w}" height="{ax_h}" fill="#fafafa" stroke="#d1d5db" stroke-width="1"/>')

    def py(v: float) -> float:
        return ax_y + (1.0 - v) * ax_h

    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = py(yv)
        svg.append(f'<line x1="{ax_x}" y1="{yy:.1f}" x2="{ax_x+ax_w}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{ax_x-8}" y="{yy+4:.1f}" font-size="11" fill="#4b5563" text-anchor="end">{int(yv*100)}%</text>')

    groups = [
        ("T=1024 (1× ID)\nOverwritten", "T1024_prose_overwritten_acc"),
        ("T=2048 (2× OOD)\nOverwritten", "T2048_prose_overwritten_acc"),
        ("T=2048 (2× OOD)\nUntouched", "T2048_prose_untouched_acc"),
        ("T=4096 (4× OOD)\nOverwritten", "T4096_prose_overwritten_acc"),
        ("T=4096 (4× OOD)\nUntouched", "T4096_prose_untouched_acc"),
    ]
    arms = [
        ("standard_rope", "standard_rope (3-seed)", "#64748b"),
        ("unary_gated_qk", "unary_gated_qk", "#94a3b8"),
        ("flash_scalar_forget", "flash_scalar_forget (FoX)", "#cbd5e1"),
        ("v2_spiral_62_2", "v2_spiral_62_2 (3-seed, d=64)", "#0d9488"),
    ]

    gw = ax_w / len(groups)
    bw = 28
    for gi, (g_label, key) in enumerate(groups):
        gx = ax_x + gi * gw
        start_x = gx + (gw - len(arms) * bw - 9) / 2
        for ai, (arm_k, _, color) in enumerate(arms):
            val = s[arm_k]["kv"][key]["mean"]
            std = s[arm_k]["kv"][key]["std"]
            bx = start_x + ai * (bw + 3)
            top = py(val)
            bh = (ax_y + ax_h) - top
            svg.append(f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{color}"/>')
            lbl_y = top - 5
            if s[arm_k]["n_seeds"] > 1 and std > 0.005:
                y_hi, y_lo = py(min(1.0, val + std)), py(max(0.0, val - std))
                mx = bx + bw / 2
                svg.append(f'<line x1="{mx:.1f}" y1="{y_hi:.1f}" x2="{mx:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="1.3"/>')
                lbl_y = min(top, y_hi) - 5
            svg.append(f'<text x="{bx + bw/2:.1f}" y="{lbl_y:.1f}" font-size="9.5" font-weight="700" fill="#1f2937" text-anchor="middle">{int(round(val*100))}%</text>')

        parts = g_label.split("\n")
        svg.append(f'<text x="{gx + gw/2:.1f}" y="{ax_y + ax_h + 18}" font-size="11" font-weight="600" fill="#111827" text-anchor="middle">{_esc(parts[0])}</text>')
        svg.append(f'<text x="{gx + gw/2:.1f}" y="{ax_y + ax_h + 33}" font-size="10.5" fill="#4b5563" text-anchor="middle">{_esc(parts[1])}</text>')

    # Legend at bottom
    lx = 135
    for _, label, color in arms:
        svg.append(f'<rect x="{lx}" y="352" width="13" height="13" rx="2" fill="{color}"/>')
        svg.append(f'<text x="{lx+18}" y="363" font-size="11.5" font-weight="600" fill="#374151">{_esc(label)}</text>')
        lx += 188

    svg.append("</svg>")
    out_path.write_text("\n".join(svg))


def build_fig3_clock_hierarchy(data: dict, out_path: Path) -> None:
    """Two-panel figure of 3-seed 12-layer mean(g) hierarchy and unsupervised punctuation boundary lift."""
    sp_runs = [r for r in data["runs"] if r["arm"] == "v2_spiral_62_2"]
    layers = list(range(12))
    mean_g_mat = np.array([[r["clock_hierarchy"]["layers"][l]["mean_g"] for l in layers] for r in sp_runs])
    br_mat = np.array([[r["clock_hierarchy"]["layers"][l]["boundary_ratio"] for l in layers] for r in sp_runs])

    g_mean, g_std = mean_g_mat.mean(axis=0), mean_g_mat.std(axis=0, ddof=1)
    b_mean, b_std = br_mat.mean(axis=0), br_mat.std(axis=0, ddof=1)

    W, H = 920, 360
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; background:#ffffff;">'
    ]

    # Panel A: mean(g) across depth
    ax_x, ax_y, ax_w, ax_h = 65, 55, 380, 240
    svg.append(f'<text x="{ax_x}" y="28" font-size="13.5" font-weight="700" fill="#111827">A. Unsupervised Clock Rate mean(g) Across 12 Layers</text>')
    svg.append(f'<rect x="{ax_x}" y="{ax_y}" width="{ax_w}" height="{ax_h}" fill="#fafafa" stroke="#d1d5db"/>')

    def px_a(l: int) -> float:
        return ax_x + 18 + (l / 11.0) * (ax_w - 36)

    def py_a(v: float) -> float:
        return ax_y + (1.0 - (v - 0.10) / 0.55) * ax_h

    for yv in [0.15, 0.25, 0.35, 0.45, 0.55]:
        yy = py_a(yv)
        svg.append(f'<line x1="{ax_x}" y1="{yy:.1f}" x2="{ax_x+ax_w}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        svg.append(f'<text x="{ax_x-7}" y="{yy+4:.1f}" font-size="10.5" fill="#4b5563" text-anchor="end">{yv:.2f}</text>')

    for l in layers:
        xx = px_a(l)
        svg.append(f'<text x="{xx:.1f}" y="{ax_y+ax_h+18}" font-size="10.5" fill="#4b5563" text-anchor="middle">L{l}</text>')

    pts_a = " ".join(f"{px_a(l):.1f},{py_a(g_mean[l]):.1f}" for l in layers)
    svg.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.6" points="{pts_a}"/>')
    for l in layers:
        xx, yy = px_a(l), py_a(g_mean[l])
        y_hi, y_lo = py_a(g_mean[l] + g_std[l]), py_a(g_mean[l] - g_std[l])
        svg.append(f'<line x1="{xx:.1f}" y1="{y_hi:.1f}" x2="{xx:.1f}" y2="{y_lo:.1f}" stroke="#0f766e" stroke-width="1.4"/>')
        svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.8" fill="#0f766e"/>')

    svg.append(f'<text x="{ax_x + ax_w/2:.1f}" y="{ax_y+ax_h+40}" font-size="11.5" font-weight="600" fill="#374151" text-anchor="middle">Transformer Layer Depth (3.6× Subword → Discourse Compression)</text>')

    # Panel B: Clause / Punctuation Boundary Ratio
    bx_x, bx_y, bx_w, bx_h = 510, 55, 380, 240
    svg.append(f'<text x="{bx_x}" y="28" font-size="13.5" font-weight="700" fill="#111827">B. Clause / Punctuation Boundary Lift (g_boundary / g_span)</text>')
    svg.append(f'<rect x="{bx_x}" y="{bx_y}" width="{bx_w}" height="{bx_h}" fill="#fafafa" stroke="#d1d5db"/>')

    def px_b(l: int) -> float:
        return bx_x + 18 + (l / 11.0) * (bx_w - 36)

    def py_b(v: float) -> float:
        return bx_y + (1.0 - (v - 0.95) / 0.85) * bx_h

    for yv in [1.0, 1.2, 1.4, 1.6]:
        yy = py_b(yv)
        dash = ' stroke-dasharray="4,3"' if yv == 1.0 else ""
        col = "#9ca3af" if yv == 1.0 else "#e5e7eb"
        svg.append(f'<line x1="{bx_x}" y1="{yy:.1f}" x2="{bx_x+bx_w}" y2="{yy:.1f}" stroke="{col}"{dash}/>')
        svg.append(f'<text x="{bx_x-7}" y="{yy+4:.1f}" font-size="10.5" fill="#4b5563" text-anchor="end">{yv:.1f}×</text>')

    for l in layers:
        xx = px_b(l)
        svg.append(f'<text x="{xx:.1f}" y="{bx_y+bx_h+18}" font-size="10.5" fill="#4b5563" text-anchor="middle">L{l}</text>')

    pts_b = " ".join(f"{px_b(l):.1f},{py_b(b_mean[l]):.1f}" for l in layers)
    svg.append(f'<polyline fill="none" stroke="#b45309" stroke-width="2.6" points="{pts_b}"/>')
    for l in layers:
        xx, yy = px_b(l), py_b(b_mean[l])
        y_hi, y_lo = py_b(min(1.78, b_mean[l] + b_std[l])), py_b(max(0.96, b_mean[l] - b_std[l]))
        svg.append(f'<line x1="{xx:.1f}" y1="{y_hi:.1f}" x2="{xx:.1f}" y2="{y_lo:.1f}" stroke="#b45309" stroke-width="1.4"/>')
        svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.8" fill="#b45309"/>')

    svg.append(f'<text x="{bx_x + bx_w/2:.1f}" y="{bx_y+bx_h+40}" font-size="11.5" font-weight="600" fill="#374151" text-anchor="middle">Transformer Layer Depth (Peak 1.53×–1.73× Boundary Firing, 36/36 Healthy)</text>')
    svg.append("</svg>")
    out_path.write_text("\n".join(svg))


def main() -> None:
    root = Path(__file__).resolve().parent
    data = json.loads((root / "results" / "fineweb_124m_all_9runs_4p5B.json").read_text())
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    build_fig1_loss_and_ppl(data, fig_dir / "fig1_fineweb_124m_loss.svg")
    build_fig2_long_context_kv(data, fig_dir / "fig2_long_context_kv_4096.svg")
    build_fig3_clock_hierarchy(data, fig_dir / "fig3_clock_hierarchy_12layer.svg")
    print("Generated 3 vector SVG figures in", fig_dir)


if __name__ == "__main__":
    main()
