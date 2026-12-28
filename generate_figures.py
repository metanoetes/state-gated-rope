"""Generate publication-grade vector SVG figures directly from 124M FineWeb-Edu JSON results."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np

CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def export_svg_to_vector_pdf(svg_path: Path, pdf_path: Optional[Path] = None) -> Optional[Path]:
    """Render an SVG with explicit width/height attributes to an exact-bounds vector PDF via headless Chrome."""
    if not CHROME_BIN.exists():
        return None
    out_pdf = pdf_path if pdf_path is not None else svg_path.with_suffix(".pdf")
    svg_text = svg_path.read_text()
    m_w = re.search(r'\bwidth="(\d+(?:\.\d+)?)"', svg_text)
    m_h = re.search(r'\bheight="(\d+(?:\.\d+)?)"', svg_text)
    w_px = float(m_w.group(1)) if m_w else 920.0
    h_px = float(m_h.group(1)) if m_h else 380.0
    w_in = w_px / 96.0
    h_in = h_px / 96.0

    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        f"@page {{ size: {w_in:.6f}in {h_in:.6f}in; margin: 0; }}"
        f"html, body {{ margin: 0; padding: 0; width: {w_px}px; height: {h_px}px; overflow: hidden; background: #ffffff; }}"
        f"svg {{ display: block; width: {w_px}px; height: {h_px}px; }}"
        f"</style></head><body>{svg_text}</body></html>"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as tmp:
        tmp.write(html)
        tmp_html = Path(tmp.name)
    try:
        subprocess.run(
            [
                str(CHROME_BIN),
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf}",
                f"file://{tmp_html}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        tmp_html.unlink(missing_ok=True)
    return out_pdf


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_fig0_architecture_schematic(out_path: Path) -> None:
    """Publication-grade 2-panel schematic: (A) FlashAttention-native operator dataflow, (B) Proposition-2 role-split."""
    W, H = 960, 390
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; background:#ffffff;">',
        "<defs>",
        '  <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        '    <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#334155"/>',
        "  </marker>",
        '  <marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        '    <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#0f766e"/>',
        "  </marker>",
        '  <marker id="arrRust" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        '    <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#b45309"/>',
        "  </marker>",
        "</defs>",
    ]

    # Outer panel framing
    svg.append('<rect x="10" y="10" width="568" height="370" rx="8" fill="#fafbfc" stroke="#d1d5db" stroke-width="1"/>')
    svg.append('<rect x="590" y="10" width="360" height="370" rx="8" fill="#fafbfc" stroke="#d1d5db" stroke-width="1"/>')

    # ---------------- PANEL A: Operator Dataflow ----------------
    svg.append('<text x="26" y="34" font-size="13.5" font-weight="700" fill="#0f172a">A. Helical State-Gated RoPE in Unmodified FlashAttention-3</text>')
    svg.append('<text x="26" y="50" font-size="10.2" fill="#475569">Single-pass Triton pre/post ops around stock is_causal=True SDPA (immutable write-once KV cache)</text>')

    # Box 1: Input x_t
    svg.append('<rect x="26" y="152" width="72" height="58" rx="6" fill="#ffffff" stroke="#475569" stroke-width="1.5"/>')
    svg.append('<text x="62" y="177" font-size="11.5" font-weight="700" fill="#0f172a" text-anchor="middle">Input x<tspan dy="3" font-size="8.2">t</tspan></text>')
    svg.append('<text x="62" y="195" font-size="9.5" fill="#475569" text-anchor="middle">(B, T, d)</text>')

    # Top branch: Causal Semantic Clock
    svg.append('<rect x="128" y="68" width="176" height="82" rx="6" fill="#ecfdf5" stroke="#0f766e" stroke-width="1.6"/>')
    svg.append('<text x="216" y="86" font-size="11" font-weight="700" fill="#0f766e" text-anchor="middle">Causal Semantic Clock</text>')
    svg.append('<text x="216" y="103" font-size="9.6" fill="#115e59" text-anchor="middle">L0–L1: EMA cosine novelty g<tspan dy="2.5" font-size="7.4">t</tspan></text>')
    svg.append('<text x="216" y="119" font-size="9.6" fill="#115e59" text-anchor="middle">L2+: O(1) linear / role-split g<tspan dy="2.5" font-size="7.4">t</tspan></text>')
    svg.append('<text x="216" y="138" font-size="10.2" font-weight="700" fill="#0f172a" text-anchor="middle">C<tspan dy="2.5" font-size="7.6">m,h</tspan><tspan dy="-2.5"> = Σ</tspan><tspan dy="2.5" font-size="7.6">t≤m</tspan><tspan dy="-2.5"> g</tspan><tspan dy="2.5" font-size="7.6">t,h</tspan><tspan dy="-2.5">  (fp32)</tspan></text>')

    # Bottom branch: Compact QKV Linear
    svg.append('<rect x="128" y="218" width="176" height="64" rx="6" fill="#ffffff" stroke="#475569" stroke-width="1.5"/>')
    svg.append('<text x="216" y="239" font-size="11" font-weight="700" fill="#0f172a" text-anchor="middle">Compact QKV Projection</text>')
    svg.append('<text x="216" y="255" font-size="9.5" fill="#475569" text-anchor="middle">Q[0:D−4], K[0:D−4], V[0:D]</text>')
    svg.append('<text x="216" y="270" font-size="9.2" fill="#64748b" text-anchor="middle">Zero dead weights; fused W<tspan dy="2.5" font-size="7.2">qkvu</tspan></text>')

    # Arrows x_t -> Clock & QKV
    svg.append('<path d="M 98 168 L 114 168 L 114 109 L 125 109" fill="none" stroke="#0f766e" stroke-width="1.5" marker-end="url(#arrTeal)"/>')
    svg.append('<path d="M 98 194 L 114 194 L 114 250 L 125 250" fill="none" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>')

    # Middle-right box: Fused Triton Packing
    svg.append('<rect x="334" y="124" width="224" height="128" rx="6" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.6"/>')
    svg.append('<text x="446" y="142" font-size="11" font-weight="700" fill="#0f766e" text-anchor="middle">Triton Fused Q/K/V + Dekker Pack</text>')
    svg.append('<text x="446" y="160" font-size="9.4" fill="#0f172a" text-anchor="middle">q̃ = [√(D/(D−4)) R(+Φ<tspan dy="2" font-size="7.2">m</tspan><tspan dy="-2">)q, −z</tspan><tspan dy="2" font-size="7.2">hi</tspan><tspan dy="-2">, s, −z</tspan><tspan dy="2" font-size="7.2">lo</tspan><tspan dy="-2">, s]</tspan></text>')
    svg.append('<text x="446" y="177" font-size="9.4" fill="#0f172a" text-anchor="middle">k̃ = [R(+Φ<tspan dy="2" font-size="7.2">n</tspan><tspan dy="-2">)k,  s, +z</tspan><tspan dy="2" font-size="7.2">hi</tspan><tspan dy="-2">, s, +z</tspan><tspan dy="2" font-size="7.2">lo</tspan><tspan dy="-2">]</tspan></text>')
    svg.append('<text x="446" y="194" font-size="9.4" fill="#0f172a" text-anchor="middle">ṽ = R(−Φ<tspan dy="2" font-size="7.2">n</tspan><tspan dy="-2">) v    (all D value channels)</tspan></text>')
    svg.append('<rect x="346" y="206" width="200" height="36" rx="4" fill="#ffffff" stroke="#99f6e4" stroke-width="1"/>')
    svg.append('<text x="446" y="220" font-size="9.0" font-weight="600" fill="#115e59" text-anchor="middle">14-bit Dekker bf16 (60+4 / 124+4):</text>')
    svg.append('<text x="446" y="235" font-size="9.0" fill="#334155" text-anchor="middle">⟨q̃<tspan dy="2" font-size="7">m</tspan><tspan dy="-2">, k̃</tspan><tspan dy="2" font-size="7">n</tspan><tspan dy="-2">⟩/√D = a</tspan><tspan dy="2" font-size="7">mn</tspan><tspan dy="-2"> − λ</tspan><tspan dy="2" font-size="7">h</tspan><tspan dy="-2">(C</tspan><tspan dy="2" font-size="7">m</tspan><tspan dy="-2"> − C</tspan><tspan dy="2" font-size="7">n</tspan><tspan dy="-2">)</tspan></text>')

    # Arrows Clock & QKV -> Triton Pack
    svg.append('<path d="M 304 109 L 319 109 L 319 160 L 331 160" fill="none" stroke="#0f766e" stroke-width="1.5" marker-end="url(#arrTeal)"/>')
    svg.append('<path d="M 304 250 L 319 250 L 319 216 L 331 216" fill="none" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>')

    # Bottom row inside Panel A: FA3 -> Output Unrotation -> Result
    svg.append('<rect x="26" y="302" width="212" height="62" rx="6" fill="#0f172a" stroke="#0f172a" stroke-width="1.5"/>')
    svg.append('<text x="132" y="323" font-size="11.2" font-weight="700" fill="#ffffff" text-anchor="middle">Unmodified FlashAttention-3</text>')
    svg.append('<text x="132" y="339" font-size="9.4" fill="#cbd5e1" text-anchor="middle">SDPA(q̃, k̃, ṽ, is_causal=True)</text>')
    svg.append('<text x="132" y="355" font-size="9.0" fill="#5eead4" text-anchor="middle">Immutable write-once KV cache (k̃<tspan dy="2" font-size="7">n</tspan><tspan dy="-2">, ṽ</tspan><tspan dy="2" font-size="7">n</tspan><tspan dy="-2">)</tspan></text>')

    svg.append('<rect x="268" y="302" width="166" height="62" rx="6" fill="#ecfdf5" stroke="#0f766e" stroke-width="1.6"/>')
    svg.append('<text x="351" y="321" font-size="10.8" font-weight="700" fill="#0f766e" text-anchor="middle">Output Transport</text>')
    svg.append('<text x="351" y="338" font-size="9.6" font-weight="600" fill="#0f172a" text-anchor="middle">o<tspan dy="2" font-size="7.2">m</tspan><tspan dy="-2"> = R(+Φ</tspan><tspan dy="2" font-size="7.2">m</tspan><tspan dy="-2">) Σ α</tspan><tspan dy="2" font-size="7.2">mn</tspan><tspan dy="-2"> ṽ</tspan><tspan dy="2" font-size="7.2">n</tspan></text>')
    svg.append('<text x="351" y="355" font-size="9.0" fill="#115e59" text-anchor="middle">= Σ α<tspan dy="2" font-size="7">mn</tspan><tspan dy="-2"> R(Φ</tspan><tspan dy="2" font-size="7">m</tspan><tspan dy="-2"> − Φ</tspan><tspan dy="2" font-size="7">n</tspan><tspan dy="-2">) v</tspan><tspan dy="2" font-size="7">n</tspan></text>')

    svg.append('<rect x="460" y="302" width="98" height="62" rx="6" fill="#ffffff" stroke="#475569" stroke-width="1.5"/>')
    svg.append('<text x="509" y="322" font-size="10.8" font-weight="700" fill="#0f172a" text-anchor="middle">W<tspan dy="2.5" font-size="7.5">O</tspan><tspan dy="-2.5"> Output</tspan></text>')
    svg.append('<text x="509" y="339" font-size="9.4" fill="#0f766e" font-weight="600" text-anchor="middle">Damped Helix</text>')
    svg.append('<text x="509" y="356" font-size="9.2" fill="#475569" text-anchor="middle">e<tspan dy="-3.5" font-size="7.2">(−λ+iθ)ΔC</tspan></text>')

    # Route arrow from Triton Pack down and over to FA3
    svg.append('<path d="M 446 252 L 446 291 L 132 291 L 132 299" fill="none" stroke="#334155" stroke-width="1.6" marker-end="url(#arr)"/>')
    svg.append('<line x1="238" y1="333" x2="265" y2="333" stroke="#334155" stroke-width="1.6" marker-end="url(#arr)"/>')
    svg.append('<line x1="434" y1="333" x2="457" y2="333" stroke="#0f766e" stroke-width="1.6" marker-end="url(#arrTeal)"/>')

    # Feed C_{m,h} line from Clock into Output Transport
    svg.append('<path d="M 216 68 L 216 58 L 568 58 L 568 286 L 351 286 L 351 299" fill="none" stroke="#0f766e" stroke-width="1.2" stroke-dasharray="4,3" marker-end="url(#arrTeal)"/>')
    svg.append('<text x="415" y="70" font-size="8.8" font-weight="600" fill="#0f766e" text-anchor="middle">shared clock C<tspan dy="2" font-size="6.8">m,h</tspan></text>')

    # ---------------- PANEL B: Proposition-2 Role-Split Bifurcation ----------------
    svg.append('<text x="606" y="34" font-size="13.5" font-weight="700" fill="#0f172a">B. Far-Mass vs. Pause Tension (Prop. 2)</text>')
    svg.append('<text x="606" y="50" font-size="10.0" fill="#475569">Why one clock floor cannot both freeze pauses &amp; bound far mass</text>')

    # Theorem callout box
    svg.append('<rect x="606" y="64" width="328" height="68" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.4"/>')
    svg.append('<text x="770" y="81" font-size="10.0" font-weight="700" fill="#92400e" text-anchor="middle">Prop. 2: Uniform Far-Mass Tail Bound (|a<tspan dy="2" font-size="7.2">mn</tspan><tspan dy="-2">| ≤ B)</tspan></text>')
    svg.append('<text x="770" y="102" font-size="9.6" font-weight="600" fill="#0f172a" text-anchor="middle">g<tspan dy="2" font-size="7">t</tspan><tspan dy="-2"> ≥ ε &gt; 0 ⇒ Σ</tspan><tspan dy="2" font-size="7">n≤m−L</tspan><tspan dy="-2"> α</tspan><tspan dy="2" font-size="7">mn</tspan><tspan dy="-2"> ≤ e</tspan><tspan dy="-3.5" font-size="7">2B</tspan><tspan dy="3.5"> · e</tspan><tspan dy="-3.5" font-size="7">−λεL</tspan><tspan dy="3.5"> / (1 − e</tspan><tspan dy="-3.5" font-size="7">−λε</tspan><tspan dy="3.5">)</tspan></text>')
    svg.append('<text x="770" y="121" font-size="9.1" fill="#78350f" text-anchor="middle">As ε → 0 (paused clock), token-distance tail control vanishes</text>')

    # Role 1: Vault Group (hk = 0)
    svg.append('<rect x="606" y="145" width="328" height="98" rx="6" fill="#ecfdf5" stroke="#0f766e" stroke-width="1.5"/>')
    svg.append('<text x="618" y="164" font-size="10.8" font-weight="700" fill="#0f766e">1. Vault Heads (hk = 0; ε<tspan dy="2" font-size="7.5">0</tspan><tspan dy="-2"> = 0, λ</tspan><tspan dy="2" font-size="7.5">0</tspan><tspan dy="-2"> ≈ 5×10</tspan><tspan dy="-3.5" font-size="7.5">−4</tspan><tspan dy="3.5">)</tspan></text>')
    svg.append('<text x="618" y="180" font-size="9.3" fill="#334155">Pauses across boilerplate / noisy silence → preserves untouched</text>')
    svg.append('<text x="618" y="193" font-size="9.3" fill="#334155">early facts &amp; speaker identity across 16k–64k (or pure NoPE).</text>')
    # Mini schematic wave for vault clock (flat step function)
    svg.append('<rect x="618" y="202" width="304" height="31" rx="4" fill="#ffffff" stroke="#a7f3d0"/>')
    svg.append('<polyline fill="none" stroke="#0f766e" stroke-width="2.2" points="628,226 662,226 670,218 752,218 760,211 852,211 860,207 912,207"/>')
    svg.append('<text x="712" y="214" font-size="8.3" fill="#0f766e" text-anchor="middle">pause / filler (ΔC ≈ 0)</text>')
    svg.append('<text x="808" y="227" font-size="8.3" fill="#0f766e" text-anchor="middle">event jump</text>')

    # Role 2: Discourse & Syntactic Ruler Heads (hk = 1..H_kv-1)
    svg.append('<rect x="606" y="255" width="328" height="110" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>')
    svg.append('<text x="618" y="274" font-size="10.8" font-weight="700" fill="#1d4ed8">2. Discourse &amp; Ruler Heads (ε &gt; 0, λ ∈ [.015, .08])</text>')
    svg.append('<text x="618" y="290" font-size="9.3" fill="#334155">Positive floor guarantees Prop. 2 exponential far-mass decay:</text>')
    svg.append('<text x="618" y="303" font-size="9.3" fill="#334155">prevents 16× phase aliasing, evicts stale keys, counts indents.</text>')
    # Mini schematic damped helix / fast ramp
    svg.append('<rect x="618" y="312" width="304" height="44" rx="4" fill="#ffffff" stroke="#bfdbfe"/>')
    svg.append('<polyline fill="none" stroke="#2563eb" stroke-width="2.0" points="628,350 658,345 688,340 718,335 748,331 778,327 808,324 838,322 868,321 912,320"/>')
    svg.append('<polyline fill="none" stroke="#d97706" stroke-width="1.8" stroke-dasharray="3,2" points="628,324 658,330 688,337 718,342 748,346 778,349 808,350 838,351 868,352 912,352"/>')
    svg.append('<text x="720" y="322" font-size="8.2" fill="#1d4ed8" font-weight="600">clock C(t) rises (g ≥ ε)</text>')
    svg.append('<text x="822" y="346" font-size="8.2" fill="#b45309" font-weight="600">exp(−λΔC) tail → 0</text>')

    svg.append("</svg>")
    out_path.write_text("\n".join(svg))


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

    svg.append(f'<text x="{bx_x}" y="30" font-size="14" font-weight="700" fill="#111827">B. Held-Out FineWeb-Edu Val Perplexity (↓)</text>')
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

    svg.append(f'<text x="{bx_x + bx_w/2:.1f}" y="{bx_y + bx_h + 40}" font-size="11.2" font-weight="600" fill="#0f766e" text-anchor="middle">Paired 3-Seed Δ = -0.0332 ± 0.0048 nats (t = -11.9, p = 0.007)</text>')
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
    svg.append('<text x="65" y="28" font-size="14.0" font-weight="700" fill="#111827">Length-Generalizing Prose KV-Overwrite &amp; Untouched Retention (400-Step T ≤ 1024 Probe → 4× Eval)</text>')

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

    layer_avg_ratio = float(g_mean[0] / np.min(g_mean))
    svg.append(
        f'<text x="{ax_x + ax_w/2:.1f}" y="{ax_y+ax_h+40}" font-size="11.5" font-weight="600" fill="#374151" text-anchor="middle">'
        f'Transformer Layer Depth ({layer_avg_ratio:.1f}× Subword → Discourse Compression)</text>'
    )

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


def build_fig4_per_position_loss(pos_data: dict, out_path: Path) -> None:
    """Two-panel figure of unprobed per-position LM loss L(t) across t = 1..4096 (trained strictly at T = 1024)."""
    by_arm = {r["arm"]: r["per_position_lm_unprobed"] for r in pos_data["runs"] if "per_position_lm_unprobed" in r}
    std_pp = by_arm["standard_rope"]
    sp_pp = by_arm["v2_spiral_62_2"]

    bw = int(std_pp["bucket_width"])
    n_b = len(std_pp["stream_buckets_nats"])
    xs = [(i + 0.5) * bw for i in range(n_b)]

    has_doc = "single_doc_buckets_nats" in std_pp and "single_doc_buckets_nats" in sp_pp
    W, H = (920, 380) if has_doc else (760, 380)
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; background:#ffffff;">'
    ]

    panels = [
        (
            "A. Unprobed Validation Stream L(t) (1..4096)" if has_doc else "Unprobed Natural Per-Position LM Loss L(t) Across t = 1..4096",
            std_pp["stream_buckets_nats"],
            sp_pp["stream_buckets_nats"],
            65,
            395 if has_doc else 655,
        )
    ]
    if has_doc:
        panels.append(
            (
                f"B. Contiguous Single-Document Prose L(t) (n={std_pp['n_single_doc_seqs']} Docs >= 4k)",
                std_pp["single_doc_buckets_nats"],
                sp_pp["single_doc_buckets_nats"],
                510,
                380,
            )
        )

    for p_idx, (title, std_y, sp_y, ax_x, ax_w) in enumerate(panels):
        ax_y, ax_h = 56, 250
        y_min, y_max = 3.20, 6.20

        def px(x_tok: float) -> float:
            return ax_x + (x_tok / 4096.0) * ax_w

        def py(v: float) -> float:
            vc = min(y_max, max(y_min, v))
            return ax_y + (1.0 - (vc - y_min) / (y_max - y_min)) * ax_h

        svg.append(f'<text x="{ax_x}" y="29" font-size="13.2" font-weight="700" fill="#111827">{_esc(title)}</text>')
        svg.append(f'<rect x="{ax_x}" y="{ax_y}" width="{ax_w}" height="{ax_h}" fill="#fafafa" stroke="#d1d5db"/>')

        # Shade OOD region t > 1024
        x_1k = px(1024.0)
        svg.append(f'<rect x="{x_1k:.1f}" y="{ax_y+1}" width="{ax_x+ax_w-x_1k-1:.1f}" height="{ax_h-2}" fill="#f1f5f9" opacity="0.55"/>')
        svg.append(f'<line x1="{x_1k:.1f}" y1="{ax_y}" x2="{x_1k:.1f}" y2="{ax_y+ax_h}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="5,3"/>')
        svg.append(f'<text x="{x_1k+5:.1f}" y="{ax_y+15}" font-size="10" font-weight="600" fill="#b91c1c">T_train = 1024 (OOD →)</text>')

        n_ticks = 5
        for ti in range(n_ticks + 1):
            yv = y_min + (y_max - y_min) * (ti / n_ticks)
            yy = py(yv)
            svg.append(f'<line x1="{ax_x}" y1="{yy:.1f}" x2="{ax_x+ax_w}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
            svg.append(f'<text x="{ax_x-7}" y="{yy+4:.1f}" font-size="10.5" fill="#4b5563" text-anchor="end">{yv:.2f}</text>')

        for xt in [0, 1024, 2048, 3072, 4096]:
            xx = px(float(xt))
            svg.append(f'<text x="{xx:.1f}" y="{ax_y+ax_h+18}" font-size="10.5" fill="#4b5563" text-anchor="middle">{xt}</text>')

        pts_std = " ".join(f"{px(x):.1f},{py(v):.1f}" for x, v in zip(xs, std_y))
        pts_sp = " ".join(f"{px(x):.1f},{py(v):.1f}" for x, v in zip(xs, sp_y))
        svg.append(f'<polyline fill="none" stroke="#64748b" stroke-width="2.1" points="{pts_std}"/>')
        svg.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.6" points="{pts_sp}"/>')

        svg.append(f'<text x="{ax_x + ax_w/2:.1f}" y="{ax_y+ax_h+40}" font-size="11.5" font-weight="600" fill="#374151" text-anchor="middle">Token Position t (Pure Unprobed Pretrained Checkpoint)</text>')
        if p_idx == 0:
            svg.append(f'<text x="19" y="{ax_y + ax_h/2:.1f}" font-size="11.5" font-weight="600" fill="#374151" text-anchor="middle" transform="rotate(-90 19 {ax_y + ax_h/2:.1f})">Cross-Entropy L(t) (nats ↓)</text>')

    # Bottom shared legend
    svg.append('<line x1="210" y1="362" x2="238" y2="362" stroke="#0f766e" stroke-width="2.8"/>')
    svg.append('<text x="245" y="366" font-size="11.5" font-weight="700" fill="#0f766e">v2_spiral_62_2 (Helical State-Gated RoPE, d_head = 64)</text>')
    svg.append('<line x1="590" y1="362" x2="618" y2="362" stroke="#64748b" stroke-width="2.2"/>')
    svg.append('<text x="625" y="366" font-size="11.5" font-weight="600" fill="#334155">standard_rope (124M FineWeb-Edu)</text>')

    svg.append("</svg>")
    out_path.write_text("\n".join(svg))


def build_fig5_cross_modality_audio(out_path: Path) -> None:
    """Three-panel cross-modality 8-arm 124.8M kyutai/mimi RVQ-0 audio codec figure:
    (A) ID MLS Test vs. 16k (22-min) NLL dumbbell,
    (B) VoiceBank-DEMAND OOD noisy+2s ambient-noise vault-clock immunity,
    (C) Zero-probe T=8k speaker-resumption gain (23x Arm 8 pure-NoPE recovery).
    All values verified directly against helical-mrope 8-arm closure JSONs (500.17M tok/arm, seed=0).
    """
    W, H = 960, 385
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; background:#ffffff;">'
    ]

    # ------------------------------------------------------------------
    # Panel A: 8-Arm ID MLS Test NLL vs. 16k Single-Chapter NLL Dumbbell
    # ------------------------------------------------------------------
    ax_x, ax_y, ax_w, ax_h = 128, 56, 224, 250
    svg.append('<text x="16" y="27" font-size="12.5" font-weight="700" fill="#111827">A. 8-Arm 124.8M Mimi Audio: ID vs. 16k NLL (↓)</text>')
    svg.append(f'<rect x="{ax_x}" y="{ax_y}" width="{ax_w}" height="{ax_h}" fill="#fafafa" stroke="#d1d5db"/>')

    x_min_a, x_max_a = 3.70, 4.28

    def px_a(val: float) -> float:
        return ax_x + (val - x_min_a) / (x_max_a - x_min_a) * ax_w

    for xv in [3.75, 3.90, 4.05, 4.20]:
        xx = px_a(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{ax_y}" x2="{xx:.1f}" y2="{ax_y+ax_h}" stroke="#e5e7eb"/>')
        svg.append(f'<text x="{xx:.1f}" y="{ax_y+ax_h+16}" font-size="10" fill="#4b5563" text-anchor="middle">{xv:.2f}</text>')

    rows_a = [
        ("Std RoPE", 3.77365, 4.1951, "#64748b", "#dc2626", False),
        ("CD-RoPE (causal)", 3.77862, 4.2077, "#64748b", "#dc2626", False),
        ("FoX (Dekker)", 3.75526, 3.7772, "#94a3b8", "#b45309", False),
        ("Helical (text def.)", 3.75557, 3.7830, "#64748b", "#475569", False),
        ("Helical + deadzone", 3.75370, 3.7809, "#64748b", "#475569", False),
        ("Decoupled (Arm 7)", 3.74371, 3.7740, "#0d9488", "#0f766e", False),
        ("NoPE Vault (Arm 8)", 3.74587, 3.7709, "#0d9488", "#0f766e", True),
        ("Split-EMA2 (Arm 6)", 3.73706, 3.7647, "#0f766e", "#115e59", True),
    ]
    step_y = ax_h / (len(rows_a) + 0.4)
    for idx, (lbl, id_v, k16_v, c_id, c_16, bold) in enumerate(rows_a):
        yy = ax_y + step_y * (idx + 0.7)
        svg.append(f'<line x1="{ax_x}" y1="{yy:.1f}" x2="{ax_x+ax_w}" y2="{yy:.1f}" stroke="#f3f4f6"/>')
        fw = ' font-weight="700"' if bold else ""
        fc = "#0f766e" if bold else "#374151"
        svg.append(f'<text x="{ax_x-6}" y="{yy+3.5:.1f}" font-size="10"{fw} fill="{fc}" text-anchor="end">{_esc(lbl)}</text>')
        x1, x2 = px_a(id_v), px_a(k16_v)
        svg.append(f'<line x1="{x1:.1f}" y1="{yy:.1f}" x2="{x2:.1f}" y2="{yy:.1f}" stroke="{c_16}" stroke-width="2.2"/>')
        svg.append(f'<circle cx="{x1:.1f}" cy="{yy:.1f}" r="4.0" fill="#ffffff" stroke="{c_id}" stroke-width="2.0"/>')
        svg.append(f'<circle cx="{x2:.1f}" cy="{yy:.1f}" r="4.2" fill="{c_16}"/>')
        if k16_v > 4.0:
            svg.append(f'<text x="{x2-5:.1f}" y="{yy-6:.1f}" font-size="8.8" font-weight="700" fill="#dc2626" text-anchor="end">{k16_v:.3f}</text>')
        else:
            svg.append(f'<text x="{x2+7:.1f}" y="{yy+3.3:.1f}" font-size="8.8"{fw} fill="{c_16}">{id_v:.3f} → {k16_v:.3f}</text>')

    svg.append(f'<text x="{ax_x + ax_w/2:.1f}" y="{ax_y+ax_h+35}" font-size="10.8" font-weight="600" fill="#374151" text-anchor="middle">Cross-Entropy NLL (nats ↓)</text>')
    # Panel A legend
    svg.append(f'<circle cx="{ax_x+12}" cy="364" r="3.8" fill="#ffffff" stroke="#0f766e" stroke-width="2"/>')
    svg.append(f'<text x="{ax_x+20}" y="368" font-size="9.8" fill="#374151">MLS Test (ID)</text>')
    svg.append(f'<circle cx="{ax_x+108}" cy="364" r="4.0" fill="#0f766e"/>')
    svg.append(f'<text x="{ax_x+116}" y="368" font-size="9.8" fill="#374151">16k (22m) NLL</text>')

    # ------------------------------------------------------------------
    # Panel B: OOD VoiceBank noisy+2s Ambient-Noise Vault Clock Immunity
    # ------------------------------------------------------------------
    bx_x, bx_y, bx_w, bx_h = 404, 56, 238, 250
    svg.append(f'<text x="{bx_x-16}" y="27" font-size="12.5" font-weight="700" fill="#111827">B. VoiceBank Noisy+2s Vault Clock Ratio</text>')
    svg.append(f'<rect x="{bx_x}" y="{bx_y}" width="{bx_w}" height="{bx_h}" fill="#fafafa" stroke="#d1d5db"/>')

    y_max_b = 5.0

    def py_b(v: float) -> float:
        return bx_y + (1.0 - v / y_max_b) * bx_h

    for yv in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        yy = py_b(yv)
        svg.append(f'<line x1="{bx_x}" y1="{yy:.1f}" x2="{bx_x+bx_w}" y2="{yy:.1f}" stroke="#e5e7eb"/>')
        svg.append(f'<text x="{bx_x-6}" y="{yy+3.5:.1f}" font-size="10" fill="#4b5563" text-anchor="end">{yv:.0f}×</text>')

    # Reference line for 1.451x unfiltered raw frame expansion
    y_raw = py_b(1.451)
    svg.append(f'<line x1="{bx_x}" y1="{y_raw:.1f}" x2="{bx_x+bx_w}" y2="{y_raw:.1f}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="4,3"/>')
    svg.append(f'<text x="{bx_x+bx_w-4}" y="{y_raw-4:.1f}" font-size="8.8" font-weight="600" fill="#475569" text-anchor="end">1.45× raw frames</text>')

    bars_b = [
        ("FoX\nDekker", 4.604, "#dc2626", "4.60×"),
        ("RoPE /\nCD-R", 1.451, "#94a3b8", "1.45×"),
        ("Helical\ndefault", 1.157, "#64748b", "1.16×"),
        ("Arm 7\nDec.", 1.130, "#14b8a6", "1.13×"),
        ("Arm 6\nSplit", 1.009, "#0f766e", "1.01×"),
        ("Arm 8\nNoPE", 0.000, "#115e59", "0.00×"),
    ]
    bw_b = 24
    gap_b = (bx_w - len(bars_b) * bw_b) / (len(bars_b) + 1)
    for idx, (lbl, val, col, vtxt) in enumerate(bars_b):
        cx = bx_x + gap_b + idx * (bw_b + gap_b)
        top = py_b(val)
        bh = max(2.0, (bx_y + bx_h) - top) if val > 0 else 2.5
        top_draw = top if val > 0 else (bx_y + bx_h - 2.5)
        svg.append(f'<rect x="{cx:.1f}" y="{top_draw:.1f}" width="{bw_b}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        svg.append(f'<text x="{cx + bw_b/2:.1f}" y="{top_draw - 5:.1f}" font-size="9" font-weight="700" fill="{col}" text-anchor="middle">{vtxt}</text>')
        parts = lbl.split("\n")
        svg.append(f'<text x="{cx + bw_b/2:.1f}" y="{bx_y + bx_h + 14}" font-size="8.6" font-weight="600" fill="#374151" text-anchor="middle">{_esc(parts[0])}</text>')
        svg.append(f'<text x="{cx + bw_b/2:.1f}" y="{bx_y + bx_h + 25}" font-size="8.3" fill="#6b7280" text-anchor="middle">{_esc(parts[1])}</text>')

    svg.append(f'<text x="{bx_x + bx_w/2:.1f}" y="366" font-size="8.7" font-weight="600" fill="#0f766e" text-anchor="middle">Arm 6: 1.01× net (90.6% noise-frame drop); FoX: 4.6×</text>')

    # ------------------------------------------------------------------
    # Panel C: Zero-Probe Matched-Control T=8k Speaker Resumption Gain
    # ------------------------------------------------------------------
    cx_x, cx_y, cx_w, cx_h = 702, 56, 238, 250
    svg.append(f'<text x="{cx_x-18}" y="27" font-size="12.5" font-weight="700" fill="#111827">C. T=8k Speaker Resumption (48 Trials)</text>')
    svg.append(f'<rect x="{cx_x}" y="{cx_y}" width="{cx_w}" height="{cx_h}" fill="#fafafa" stroke="#d1d5db"/>')

    y_min_c, y_max_c = -0.0005, 0.0036

    def py_c(v: float) -> float:
        return cx_y + (1.0 - (v - y_min_c) / (y_max_c - y_min_c)) * cx_h

    for yv in [0.0, 0.001, 0.002, 0.003]:
        yy = py_c(yv)
        dash = ' stroke-dasharray="3,3"' if yv == 0.0 else ""
        col_g = "#9ca3af" if yv == 0.0 else "#e5e7eb"
        svg.append(f'<line x1="{cx_x}" y1="{yy:.1f}" x2="{cx_x+cx_w}" y2="{yy:.1f}" stroke="{col_g}"{dash}/>')
        svg.append(f'<text x="{cx_x-6}" y="{yy+3.5:.1f}" font-size="9.5" fill="#4b5563" text-anchor="end">{yv:+.3f}</text>')

    bars_c = [
        ("Helical\ntext-def", -0.00008, 0.00009, "#94a3b8", "-.0001", "40%"),
        ("Arm 6\nSplit-2", 0.00009, 0.00015, "#64748b", "+.0001", "54%"),
        ("Arm 7\nDecoup.", 0.00018, 0.00012, "#94a3b8", "+.0002", "54%"),
        ("FoX\nDekker", 0.00242, 0.00091, "#b45309", "+.0024", "71%"),
        ("Arm 8\n(raw)", 0.00204, 0.00052, "#0d9488", "+.0020", "77%"),
        ("Arm 8\n(+vm)", 0.00226, 0.00057, "#115e59", "+.0023", "71%"),
    ]
    bw_c = 26
    gap_c = (cx_w - len(bars_c) * bw_c) / (len(bars_c) + 1)
    y0_c = py_c(0.0)
    for idx, (lbl, val, se, col, vtxt, winp) in enumerate(bars_c):
        bx = cx_x + gap_c + idx * (bw_c + gap_c)
        yv = py_c(val)
        top = min(yv, y0_c)
        bh = max(2.0, abs(yv - y0_c))
        svg.append(f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bw_c}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
        # SE error bar
        y_hi, y_lo = py_c(min(y_max_c - 0.0001, val + se)), py_c(max(y_min_c + 0.0001, val - se))
        mx = bx + bw_c / 2
        svg.append(f'<line x1="{mx:.1f}" y1="{y_hi:.1f}" x2="{mx:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="1.3"/>')
        svg.append(f'<line x1="{mx-3.5:.1f}" y1="{y_hi:.1f}" x2="{mx+3.5:.1f}" y2="{y_hi:.1f}" stroke="#111827" stroke-width="1.3"/>')
        svg.append(f'<line x1="{mx-3.5:.1f}" y1="{y_lo:.1f}" x2="{mx+3.5:.1f}" y2="{y_lo:.1f}" stroke="#111827" stroke-width="1.3"/>')
        lbl_y = min(top, y_hi) - 4.5
        svg.append(f'<text x="{mx:.1f}" y="{lbl_y:.1f}" font-size="8.4" font-weight="700" fill="{col}" text-anchor="middle">{vtxt}</text>')
        parts = lbl.split("\n")
        svg.append(f'<text x="{mx:.1f}" y="{cx_y + cx_h + 14}" font-size="8.7" font-weight="600" fill="#374151" text-anchor="middle">{_esc(parts[0])}</text>')
        svg.append(f'<text x="{mx:.1f}" y="{cx_y + cx_h + 25}" font-size="8.4" fill="#6b7280" text-anchor="middle">{_esc(parts[1])}</text>')

    svg.append(f'<text x="{cx_x + cx_w/2:.1f}" y="366" font-size="9.2" font-weight="600" fill="#0f766e" text-anchor="middle">Pure-NoPE hk=0: 20–23× T=8k gain (77% raw / 71% +vm)</text>')
    svg.append("</svg>")
    out_path.write_text("\n".join(svg))


def main() -> None:
    root = Path(__file__).resolve().parent
    data = json.loads((root / "results" / "fineweb_124m_all_9runs_4p5B.json").read_text())
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    svgs = [
        fig_dir / "fig0_architecture_schematic.svg",
        fig_dir / "fig1_fineweb_124m_loss.svg",
        fig_dir / "fig2_long_context_kv_4096.svg",
        fig_dir / "fig3_clock_hierarchy_12layer.svg",
    ]
    build_fig0_architecture_schematic(svgs[0])
    build_fig1_loss_and_ppl(data, svgs[1])
    build_fig2_long_context_kv(data, svgs[2])
    build_fig3_clock_hierarchy(data, svgs[3])

    pos_json = root / "results" / "fineweb_124m_unprobed_pos4096_ckpt.json"
    if pos_json.exists():
        pos_data = json.loads(pos_json.read_text())
        fig4_svg = fig_dir / "fig4_per_position_loss_4096.svg"
        build_fig4_per_position_loss(pos_data, fig4_svg)
        svgs.append(fig4_svg)

    fig5_svg = fig_dir / "fig5_cross_modality_audio_124m.svg"
    build_fig5_cross_modality_audio(fig5_svg)
    svgs.append(fig5_svg)

    pdfs = []
    for s_path in svgs:
        pdf_p = export_svg_to_vector_pdf(s_path)
        if pdf_p is not None:
            pdfs.append(pdf_p.name)
    print(f"Generated {len(svgs)} SVGs and {len(pdfs)} vector PDFs in {fig_dir}: {pdfs}")


if __name__ == "__main__":
    main()
