"""Generate monochrome SVG brand & technical visuals directly with `rtgeomdl`.

Every curved stroke in the `RTGEOMDL` wordmark and every curve/basis plot in
the rational-weight diagram is evaluated via `rtgeomdl.NurbsCurve` and
`rtgeomdl.basis_funs`.

Run:
    uv run --no-sync python scripts/generate_assets.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from rtgeomdl import NurbsCurve, basis_funs, find_span

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "ink": "#0F172A",
        "ink_soft": "#334155",
        "muted": "#64748B",
        "subtle": "#94A3B8",
        "faint": "#CBD5E1",
        "grid": "#E2E8F0",
        "surface": "#FFFFFF",
    },
    "dark": {
        "ink": "#F8FAFC",
        "ink_soft": "#CBD5E1",
        "muted": "#94A3B8",
        "subtle": "#64748B",
        "faint": "#30363D",
        "grid": "#21262D",
        "surface": "#0D1117",
    },
}

FONT_MONO = (
    "ui-monospace, 'SFMono-Regular', Menlo, Monaco, Consolas, "
    "'Liberation Mono', 'Courier New', monospace"
)


@dataclass
class StrokeSpec:
    curve: NurbsCurve
    samples: int
    show_polygon: bool = False
    show_nodes: bool = True
    linejoin: str = "round"


def _line_curve(points: list[tuple[float, float]]) -> NurbsCurve:
    """Degree-1 B-spline polyline evaluated through `rtgeomdl`."""
    ctrlpts = np.asarray(points, dtype=np.float64)
    n = len(points)
    if n == 2:
        knots = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    else:
        interior = np.linspace(0.0, 1.0, n)[1:-1]
        knots = np.concatenate([[0.0, 0.0], interior, [1.0, 1.0]])
    return NurbsCurve(degree=1, ctrlpts=ctrlpts, knots=knots)


def _rational_elliptical_arc_ctrlpts(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    theta0_deg: float,
    theta1_deg: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], float]:
    """Exact degree-2 rational NURBS control points (P0, P1, P2) and weight w1 for an elliptical arc."""
    t0 = math.radians(theta0_deg)
    t1 = math.radians(theta1_deg)
    mid = 0.5 * (t0 + t1)
    half = 0.5 * (t1 - t0)
    w1 = math.cos(half)

    p0 = (cx + rx * math.cos(t0), cy + ry * math.sin(t0))
    p2 = (cx + rx * math.cos(t1), cy + ry * math.sin(t1))
    p1 = (cx + (rx / w1) * math.cos(mid), cy + (ry / w1) * math.sin(mid))
    return p0, p1, p2, w1


def _multi_arc_rational_curve(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    segments_deg: list[tuple[float, float]],
) -> NurbsCurve:
    """Stitch consecutive rational quadratic elliptical arcs into a single NurbsCurve."""
    pts: list[tuple[float, float]] = []
    weights: list[float] = []
    for idx, (a0, a1) in enumerate(segments_deg):
        p0, p1, p2, w1 = _rational_elliptical_arc_ctrlpts(cx, cy, rx, ry, a0, a1)
        if idx == 0:
            pts.append(p0)
            weights.append(1.0)
        pts.append(p1)
        weights.append(w1)
        pts.append(p2)
        weights.append(1.0)

    k = len(segments_deg)
    knots: list[float] = [0.0, 0.0, 0.0]
    for i in range(1, k):
        u = i / k
        knots.extend([u, u])
    knots.extend([1.0, 1.0, 1.0])

    return NurbsCurve(
        degree=2,
        ctrlpts=np.asarray(pts, dtype=np.float64),
        knots=np.asarray(knots, dtype=np.float64),
        weights=np.asarray(weights, dtype=np.float64),
    )


def _offset_curve(curve: NurbsCurve, dx: float) -> NurbsCurve:
    pts = curve.ctrlpts.copy()
    pts[:, 0] += dx
    return NurbsCurve(
        degree=curve.degree,
        ctrlpts=pts,
        knots=curve.knots.copy(),
        weights=None if curve.weights is None else curve.weights.copy(),
    )


def _build_wordmark_glyphs() -> tuple[list[tuple[str, float, float, list[StrokeSpec]]], float]:
    """Build all 8 glyphs of `RTGEOMDL` in letter-space (y in [0, 104])."""
    h = 104.0
    mid = 52.0
    gap = 32.0

    glyph_defs: list[tuple[str, float, list[StrokeSpec]]] = []

    # R (width = 66): stem + top/mid bars + exact rational semicircle bowl + diagonal leg
    r_bowl = _multi_arc_rational_curve(
        cx=38.0,
        cy=78.0,
        rx=26.0,
        ry=26.0,
        segments_deg=[(90.0, 0.0), (0.0, -90.0)],
    )
    glyph_defs.append(
        (
            "R",
            66.0,
            [
                StrokeSpec(_line_curve([(0.0, 0.0), (0.0, h), (38.0, h)]), samples=3, linejoin="miter"),
                StrokeSpec(r_bowl, samples=64, show_polygon=True),
                StrokeSpec(_line_curve([(38.0, mid), (0.0, mid)]), samples=2),
                StrokeSpec(_line_curve([(38.0, mid), (65.0, 0.0)]), samples=2),
            ],
        )
    )

    # T (width = 64)
    glyph_defs.append(
        (
            "T",
            64.0,
            [
                StrokeSpec(_line_curve([(0.0, h), (64.0, h)]), samples=2),
                StrokeSpec(_line_curve([(32.0, h), (32.0, 0.0)]), samples=2),
            ],
        )
    )

    # G (width = 76): exact 4-span rational elliptical C-arc + horizontal spur
    g_arc = _multi_arc_rational_curve(
        cx=38.0,
        cy=mid,
        rx=38.0,
        ry=mid,
        segments_deg=[(36.0, 90.0), (90.0, 180.0), (180.0, 270.0), (270.0, 360.0)],
    )
    glyph_defs.append(
        (
            "G",
            76.0,
            [
                StrokeSpec(g_arc, samples=128, show_polygon=True),
                StrokeSpec(_line_curve([(76.0, mid), (42.0, mid)]), samples=2),
            ],
        )
    )

    # E (width = 58)
    glyph_defs.append(
        (
            "E",
            58.0,
            [
                StrokeSpec(_line_curve([(58.0, h), (0.0, h), (0.0, 0.0), (58.0, 0.0)]), samples=4, linejoin="miter"),
                StrokeSpec(_line_curve([(0.0, mid), (48.0, mid)]), samples=2),
            ],
        )
    )

    # O (width = 76): textbook 9-point closed rational NURBS ellipse
    o_loop = _multi_arc_rational_curve(
        cx=38.0,
        cy=mid,
        rx=38.0,
        ry=mid,
        segments_deg=[(0.0, 90.0), (90.0, 180.0), (180.0, 270.0), (270.0, 360.0)],
    )
    glyph_defs.append(("O", 76.0, [StrokeSpec(o_loop, samples=144, show_polygon=True)]))

    # M (width = 82)
    glyph_defs.append(
        (
            "M",
            82.0,
            [
                StrokeSpec(
                    _line_curve([(0.0, 0.0), (0.0, h), (41.0, 28.0), (82.0, h), (82.0, 0.0)]),
                    samples=5,
                    linejoin="round",
                )
            ],
        )
    )

    # D (width = 70): vertical stem + exact 2-span rational half-ellipse
    d_arc = _multi_arc_rational_curve(
        cx=20.0,
        cy=mid,
        rx=50.0,
        ry=mid,
        segments_deg=[(90.0, 0.0), (0.0, -90.0)],
    )
    glyph_defs.append(
        (
            "D",
            70.0,
            [
                StrokeSpec(_line_curve([(20.0, 0.0), (0.0, 0.0), (0.0, h), (20.0, h)]), samples=4, linejoin="miter"),
                StrokeSpec(d_arc, samples=96, show_polygon=True),
            ],
        )
    )

    # L (width = 54)
    glyph_defs.append(
        (
            "L",
            54.0,
            [StrokeSpec(_line_curve([(0.0, h), (0.0, 0.0), (54.0, 0.0)]), samples=3, linejoin="miter")],
        )
    )

    placed: list[tuple[str, float, float, list[StrokeSpec]]] = []
    cursor_x = 0.0
    for ch, width, strokes in glyph_defs:
        shifted = [
            StrokeSpec(
                curve=_offset_curve(s.curve, cursor_x),
                samples=s.samples,
                show_polygon=s.show_polygon,
                show_nodes=s.show_nodes,
                linejoin=s.linejoin,
            )
            for s in strokes
        ]
        placed.append((ch, cursor_x, width, shifted))
        cursor_x += width + gap

    total_width = cursor_x - gap
    return placed, total_width


def _fmt_points(pts: np.ndarray, x_off: float, y_base: float) -> str:
    return " ".join(f"{x_off + p[0]:.2f},{y_base - p[1]:.2f}" for p in pts)


def _dedupe_nodes(nodes: Iterable[tuple[float, float, bool]]) -> list[tuple[float, float, bool]]:
    """Merge coincident control points, keeping weighted=True if any coincident pole is weighted."""
    merged: list[tuple[float, float, bool]] = []
    for x, y, weighted in nodes:
        found = False
        for i, (mx, my, mw) in enumerate(merged):
            if abs(x - mx) < 0.25 and abs(y - my) < 0.25:
                merged[i] = (mx, my, mw or weighted)
                found = True
                break
        if not found:
            merged.append((x, y, weighted))
    return merged


def render_logo_svg(theme_name: str) -> str:
    t = THEMES[theme_name]
    width, height = 960, 232
    glyphs, word_w = _build_wordmark_glyphs()

    x_off = (width - word_w) * 0.5
    y_base = 158.0  # y=0 in letter-space maps to 158.0; y=104 maps to 54.0
    y_top = y_base - 104.0
    y_mid = y_base - 52.0

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="RTGEOMDL logo rendered with rtgeomdl rational NURBS curves">',
        "  <title>RTGEOMDL — Pure Rust Real-Time NURBS Engine</title>",
        "  <defs>",
        "    <style>",
        f"      .meta {{ font-family: {FONT_MONO}; font-size: 10.5px; letter-spacing: 0.14em; fill: {t['muted']}; }}",
        f"      .tick {{ font-family: {FONT_MONO}; font-size: 9px; letter-spacing: 0.04em; fill: {t['subtle']}; }}",
        "    </style>",
        "  </defs>",
        "",
        "  <!-- Architectural CAD construction guides -->",
        '  <g id="guides">',
    ]

    x_left_guide = x_off - 36.0
    x_right_guide = x_off + word_w + 36.0

    # Horizontal metric lines (cap-height, midline, baseline)
    for y_line, label, dash in [
        (y_top, "1.0", "2 4"),
        (y_mid, "0.5", "1.5 5"),
        (y_base, "0.0", "2 4"),
    ]:
        lines.append(
            f'    <line x1="{x_left_guide:.1f}" y1="{y_line:.1f}" x2="{x_right_guide:.1f}" y2="{y_line:.1f}" '
            f'stroke="{t["faint"]}" stroke-width="0.9" stroke-dasharray="{dash}" />'
        )
        lines.append(
            f'    <text x="{x_left_guide - 8.0:.1f}" y="{y_line + 3.0:.1f}" text-anchor="end" class="tick">{label}</text>'
        )

    # Subtle vertical glyph-boundary ticks above cap-height & registration crosshairs
    for ch, gx, gw, _ in glyphs:
        cx = x_off + gx + gw * 0.5
        lines.append(
            f'    <line x1="{x_off + gx:.1f}" y1="{y_top - 16.0:.1f}" x2="{x_off + gx:.1f}" y2="{y_top - 9.0:.1f}" '
            f'stroke="{t["faint"]}" stroke-width="0.9" />'
        )
        lines.append(
            f'    <line x1="{x_off + gx + gw:.1f}" y1="{y_top - 16.0:.1f}" x2="{x_off + gx + gw:.1f}" y2="{y_top - 9.0:.1f}" '
            f'stroke="{t["faint"]}" stroke-width="0.9" />'
        )
        # Subtle center-axis hairline on symmetric letters T, O, M
        if ch in ("T", "O", "M"):
            lines.append(
                f'    <line x1="{cx:.1f}" y1="{y_top - 12.0:.1f}" x2="{cx:.1f}" y2="{y_base + 12.0:.1f}" '
                f'stroke="{t["grid"]}" stroke-width="0.8" stroke-dasharray="2 4" />'
            )

    # Corner registration crosshairs
    for rx, ry in [
        (x_left_guide, y_top - 22.0),
        (x_right_guide, y_top - 22.0),
        (x_left_guide, y_base + 22.0),
        (x_right_guide, y_base + 22.0),
    ]:
        lines.append(
            f'    <path d="M {rx - 4:.1f} {ry:.1f} h 8 M {rx:.1f} {ry - 4:.1f} v 8" '
            f'stroke="{t["subtle"]}" stroke-width="0.9" />'
        )
    lines.append("  </g>")
    lines.append("")

    # Layer 1: Control polygons (dashed construction cages for rational curves)
    lines.append("  <!-- NURBS control polygons -->")
    lines.append('  <g id="control-polygons" fill="none">')
    for _, _, _, strokes in glyphs:
        for spec in strokes:
            if not spec.show_polygon:
                continue
            pts_str = _fmt_points(spec.curve.ctrlpts, x_off, y_base)
            lines.append(
                f'    <polyline points="{pts_str}" stroke="{t["muted"]}" '
                f'stroke-width="1.15" stroke-dasharray="3.2 3.2" stroke-linejoin="miter" opacity="0.72" />'
            )
    lines.append("  </g>")
    lines.append("")

    # Layer 2: Main NURBS strokes evaluated directly by `rtgeomdl.NurbsCurve.eval_batch`
    lines.append("  <!-- Wordmark strokes evaluated via rtgeomdl.NurbsCurve.eval_batch -->")
    lines.append('  <g id="nurbs-strokes" fill="none">')
    all_nodes: list[tuple[float, float, bool]] = []
    for _, _, _, strokes in glyphs:
        for spec in strokes:
            u0, u1 = spec.curve.domain
            u = np.linspace(u0, u1, spec.samples, dtype=np.float64)
            evaluated = spec.curve.eval_batch(u)
            pts_str = _fmt_points(evaluated, x_off, y_base)
            lines.append(
                f'    <polyline points="{pts_str}" stroke="{t["ink"]}" '
                f'stroke-width="5.2" stroke-linecap="round" stroke-linejoin="{spec.linejoin}" />'
            )

            if spec.show_nodes:
                cpts = spec.curve.ctrlpts
                w = spec.curve.weights
                for i in range(len(cpts)):
                    is_weighted = w is not None and abs(float(w[i]) - 1.0) > 1e-6
                    all_nodes.append((float(cpts[i, 0]), float(cpts[i, 1]), is_weighted))
    lines.append("  </g>")
    lines.append("")

    # Layer 3: Control points & rational weighted poles
    lines.append("  <!-- Control points (w=1) and rational weighted poles (w<1) -->")
    lines.append('  <g id="control-points">')
    for nx, ny, weighted in _dedupe_nodes(all_nodes):
        sx = x_off + nx
        sy = y_base - ny
        if weighted:
            # Double-ring rational pole marker (e.g. w = sqrt(2)/2)
            lines.append(
                f'    <circle cx="{sx:.2f}" cy="{sy:.2f}" r="5.2" fill="{t["surface"]}" '
                f'stroke="{t["ink"]}" stroke-width="1.25" />'
            )
            lines.append(
                f'    <circle cx="{sx:.2f}" cy="{sy:.2f}" r="2.0" fill="{t["ink"]}" />'
            )
        else:
            # Crisp small control point node
            lines.append(
                f'    <circle cx="{sx:.2f}" cy="{sy:.2f}" r="2.35" fill="{t["surface"]}" '
                f'stroke="{t["ink_soft"]}" stroke-width="1.2" />'
            )
    lines.append("  </g>")
    lines.append("")

    # Layer 4: Minimalist bottom caption & symbol legend
    y_footer = 204.0
    lines.append("  <!-- Footer metadata & legend -->")
    lines.append('  <g id="footer">')
    lines.append(
        f'    <text x="{x_off:.1f}" y="{y_footer:.1f}" class="meta">'
        "RATIONAL NURBS · PURE RUST CORE · ZERO-COPY NUMPY"
        "</text>"
    )

    # Compact legend flush-aligned to the right edge of the wordmark
    leg_x = x_off + word_w
    lines.append(
        f'    <circle cx="{leg_x - 146:.1f}" cy="{y_footer - 3.5:.1f}" r="2.4" fill="{t["surface"]}" '
        f'stroke="{t["ink_soft"]}" stroke-width="1.2" />'
    )
    lines.append(
        f'    <text x="{leg_x - 138:.1f}" y="{y_footer:.1f}" class="tick">w = 1</text>'
    )
    lines.append(
        f'    <circle cx="{leg_x - 90:.1f}" cy="{y_footer - 3.5:.1f}" r="4.6" fill="{t["surface"]}" '
        f'stroke="{t["ink"]}" stroke-width="1.2" />'
    )
    lines.append(
        f'    <circle cx="{leg_x - 90:.1f}" cy="{y_footer - 3.5:.1f}" r="1.8" fill="{t["ink"]}" />'
    )
    lines.append(
        f'    <text x="{leg_x:.1f}" y="{y_footer:.1f}" text-anchor="end" class="tick">w = cos(Δθ/2)</text>'
    )
    lines.append("  </g>")
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_rational_weights_svg(theme_name: str) -> str:
    """Two-panel monochrome technical diagram evaluated directly by `rtgeomdl`."""
    t = THEMES[theme_name]
    width, height = 880, 336

    # Left panel: 90-degree control cage in [0, 1] x [0, 1]
    lx0, ly0, lsize = 76.0, 282.0, 206.0
    ctrlpts = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    u = np.linspace(0.0, 1.0, 200, dtype=np.float64)

    # Right panel: Rational basis functions R_{i,2}(u) for w1 = sqrt(2)/2
    rx0, ry0, rw, rh = 440.0, 282.0, 384.0, 206.0

    def map_left(pt: np.ndarray) -> tuple[float, float]:
        return lx0 + float(pt[0]) * lsize, ly0 - float(pt[1]) * lsize

    def map_right(ux: float, vy: float) -> tuple[float, float]:
        return rx0 + ux * rw, ry0 - vy * rh

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Rational NURBS weight family and basis functions evaluated with rtgeomdl">',
        "  <title>Rational NURBS Weight Family and Basis Functions — Computed with rtgeomdl</title>",
        "  <defs>",
        "    <style>",
        f"      .title {{ font-family: {FONT_MONO}; font-size: 11px; font-weight: 600; letter-spacing: 0.08em; fill: {t['ink']}; }}",
        f"      .sub {{ font-family: {FONT_MONO}; font-size: 9.5px; letter-spacing: 0.02em; fill: {t['muted']}; }}",
        f"      .lbl {{ font-family: {FONT_MONO}; font-size: 9.5px; fill: {t['ink_soft']}; }}",
        f"      .lbl-bold {{ font-family: {FONT_MONO}; font-size: 9.5px; font-weight: 700; fill: {t['ink']}; }}",
        f"      .axis {{ font-family: {FONT_MONO}; font-size: 9px; fill: {t['subtle']}; }}",
        "    </style>",
        "  </defs>",
        "",
        "  <!-- Panel titles -->",
        f'  <text x="{lx0:.1f}" y="28" class="title">01 / RATIONAL WEIGHT FAMILY (p = 2)</text>',
        f'  <text x="{lx0:.1f}" y="44" class="sub">Exact arc at w₁ = √2/2 vs. B-spline (w₁ = 1)</text>',
        f'  <text x="{rx0:.1f}" y="28" class="title">02 / RATIONAL BASIS Rᵢ,₂(u) AT w₁ = √2/2</text>',
        f'  <text x="{rx0:.1f}" y="44" class="sub">Partition of unity Σ Rᵢ,₂(u) = 1 via rtgeomdl.basis_funs</text>',
        "",
        "  <!-- Left panel grid & axes -->",
        '  <g id="left-grid">',
    ]

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = lx0 + frac * lsize
        gy = ly0 - frac * lsize
        lines.append(
            f'    <line x1="{gx:.1f}" y1="{ly0 - lsize:.1f}" x2="{gx:.1f}" y2="{ly0:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="0.85" />'
        )
        lines.append(
            f'    <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lsize:.1f}" y2="{gy:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="0.85" />'
        )
    lines.append(
        f'    <rect x="{lx0:.1f}" y="{ly0 - lsize:.1f}" width="{lsize:.1f}" height="{lsize:.1f}" '
        f'fill="none" stroke="{t["faint"]}" stroke-width="1.0" />'
    )
    # Axes ticks
    for frac, txt in [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")]:
        lines.append(
            f'    <text x="{lx0 + frac * lsize:.1f}" y="{ly0 + 16:.1f}" text-anchor="middle" class="axis">{txt}</text>'
        )
        lines.append(
            f'    <text x="{lx0 - 8:.1f}" y="{ly0 - frac * lsize + 3:.1f}" text-anchor="end" class="axis">{txt}</text>'
        )
    lines.append("  </g>")

    # Control polygon P0 - P1 - P2
    p0s = map_left(ctrlpts[0])
    p1s = map_left(ctrlpts[1])
    p2s = map_left(ctrlpts[2])
    lines.append(
        f'  <polyline points="{p0s[0]:.2f},{p0s[1]:.2f} {p1s[0]:.2f},{p1s[1]:.2f} {p2s[0]:.2f},{p2s[1]:.2f}" '
        f'fill="none" stroke="{t["muted"]}" stroke-width="1.2" stroke-dasharray="4 3" />'
    )

    # Diagonal symmetry line from origin (0,0) to P1=(1,1) showing radial pull
    orig_s = map_left(np.array([0.0, 0.0]))
    lines.append(
        f'  <line x1="{orig_s[0]:.2f}" y1="{orig_s[1]:.2f}" x2="{p1s[0]:.2f}" y2="{p1s[1]:.2f}" '
        f'stroke="{t["faint"]}" stroke-width="0.9" stroke-dasharray="2 3" />'
    )

    # Evaluate rational family with rtgeomdl
    w_exact = math.sqrt(2.0) / 2.0
    weight_specs = [
        (0.25, t["subtle"], 1.25, "3 3", "w₁ = 0.25", (-24.0, 14.0), False),
        (w_exact, t["ink"], 2.8, "", "w₁ = √2/2 (exact arc)", (-18.0, 18.0), True),
        (1.00, t["ink_soft"], 1.5, "", "w₁ = 1.0 (B-spline)", (10.0, -4.0), False),
        (2.50, t["muted"], 1.3, "", "w₁ = 2.5", (10.0, -2.0), False),
        (8.00, t["subtle"], 1.15, "2 2", "w₁ = 8.0", (8.0, 4.0), False),
    ]

    lines.append('  <g id="weight-curves" fill="none">')
    label_elements: list[str] = []
    for w1, stroke, sw, dash, label, (dx, dy), is_exact in weight_specs:
        weights = np.array([1.0, w1, 1.0], dtype=np.float64)
        crv = NurbsCurve(degree=2, ctrlpts=ctrlpts, knots=knots, weights=weights)
        pts = crv.eval_batch(u)
        poly = " ".join(f"{lx0 + p[0] * lsize:.2f},{ly0 - p[1] * lsize:.2f}" for p in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'    <polyline points="{poly}" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linecap="round"{dash_attr} />'
        )
        # Place neat callout dot at midpoint u = 0.5
        mid_pt = crv.eval(0.5)
        mx, my = map_left(mid_pt)
        if is_exact:
            label_elements.append(
                f'    <circle cx="{mx:.2f}" cy="{my:.2f}" r="3.2" fill="{t["ink"]}" />'
            )
            label_elements.append(
                f'    <text x="{lx0 + lsize + 12:.1f}" y="{my + 30:.1f}" class="lbl-bold">w₁ = √2/2</text>'
            )
            label_elements.append(
                f'    <text x="{lx0 + lsize + 12:.1f}" y="{my + 42:.1f}" class="axis">(exact circle)</text>'
            )
            label_elements.append(
                f'    <line x1="{mx + 3:.1f}" y1="{my + 2:.1f}" x2="{lx0 + lsize + 8:.1f}" y2="{my + 27:.1f}" '
                f'stroke="{t["ink_soft"]}" stroke-width="0.9" />'
            )
        elif w1 == 0.25:
            label_elements.append(
                f'    <text x="{mx - 10:.1f}" y="{my + 24:.1f}" text-anchor="end" class="axis">{label}</text>'
            )
        elif w1 == 1.0:
            label_elements.append(
                f'    <text x="{lx0 + lsize + 12:.1f}" y="{my + 8:.1f}" class="lbl">w₁ = 1.0</text>'
            )
            label_elements.append(
                f'    <line x1="{mx + 3:.1f}" y1="{my + 1:.1f}" x2="{lx0 + lsize + 8:.1f}" y2="{my + 5:.1f}" '
                f'stroke="{t["faint"]}" stroke-width="0.8" />'
            )
        elif w1 == 2.5:
            label_elements.append(
                f'    <text x="{lx0 + lsize + 12:.1f}" y="{my + 2:.1f}" class="axis">w₁ = 2.5</text>'
            )
            label_elements.append(
                f'    <line x1="{mx + 3:.1f}" y1="{my:.1f}" x2="{lx0 + lsize + 8:.1f}" y2="{my - 1:.1f}" '
                f'stroke="{t["faint"]}" stroke-width="0.8" />'
            )
        elif w1 == 8.0:
            label_elements.append(
                f'    <text x="{lx0 + lsize + 12:.1f}" y="{my - 1:.1f}" class="axis">w₁ = 8.0</text>'
            )
            label_elements.append(
                f'    <line x1="{mx + 3:.1f}" y1="{my - 1:.1f}" x2="{lx0 + lsize + 8:.1f}" y2="{my - 4:.1f}" '
                f'stroke="{t["faint"]}" stroke-width="0.8" />'
            )
    lines.append("  </g>")

    # Control point markers on left panel
    lines.append('  <g id="left-nodes">')
    lines.extend(label_elements)
    for idx, (sx, sy) in enumerate([p0s, p1s, p2s]):
        if idx == 1:
            lines.append(
                f'    <circle cx="{sx:.2f}" cy="{sy:.2f}" r="5.0" fill="{t["surface"]}" '
                f'stroke="{t["ink"]}" stroke-width="1.3" />'
            )
            lines.append(f'    <circle cx="{sx:.2f}" cy="{sy:.2f}" r="2.0" fill="{t["ink"]}" />')
            lines.append(f'    <text x="{sx + 9:.1f}" y="{sy - 8:.1f}" class="lbl-bold">P₁(1,1)</text>')
        else:
            lines.append(
                f'    <circle cx="{sx:.2f}" cy="{sy:.2f}" r="3.0" fill="{t["surface"]}" '
                f'stroke="{t["ink"]}" stroke-width="1.3" />'
            )
            lbl = "P₀(1,0)" if idx == 0 else "P₂(0,1)"
            ox, oy = (8.0, 4.0) if idx == 0 else (-6.0, -8.0)
            anchor = "start" if idx == 0 else "end"
            lines.append(
                f'    <text x="{sx + ox:.1f}" y="{sy + oy:.1f}" text-anchor="{anchor}" class="lbl">{lbl}</text>'
            )
    lines.append("  </g>")

    # Right panel: Grid + Rational basis functions computed with rtgeomdl.find_span & basis_funs
    lines.append('  <g id="right-grid">')
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = rx0 + frac * rw
        gy = ry0 - frac * rh
        lines.append(
            f'    <line x1="{gx:.1f}" y1="{ry0 - rh:.1f}" x2="{gx:.1f}" y2="{ry0:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="0.85" />'
        )
        lines.append(
            f'    <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="0.85" />'
        )
    lines.append(
        f'    <rect x="{rx0:.1f}" y="{ry0 - rh:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
        f'fill="none" stroke="{t["faint"]}" stroke-width="1.0" />'
    )
    for frac, txt in [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")]:
        lines.append(
            f'    <text x="{rx0 + frac * rw:.1f}" y="{ry0 + 16:.1f}" text-anchor="middle" class="axis">u = {txt}</text>'
        )
        lines.append(
            f'    <text x="{rx0 - 8:.1f}" y="{ry0 - frac * rh + 3:.1f}" text-anchor="end" class="axis">{txt}</text>'
        )
    lines.append("  </g>")

    w_vec = np.array([1.0, w_exact, 1.0], dtype=np.float64)
    r_vals = np.zeros((len(u), 3), dtype=np.float64)
    for i, ui in enumerate(u):
        span = find_span(2, 2, float(ui), knots)
        n_vec = basis_funs(span, float(ui), 2, knots)
        wn = n_vec * w_vec
        r_vals[i] = wn / np.sum(wn)

    basis_styles = [
        (0, t["muted"], 1.7, "5 3", "R₀,₂(u)", 0.16),
        (1, t["ink"], 2.5, "", "R₁,₂(u) (weighted)", 0.50),
        (2, t["ink_soft"], 1.7, "2 2", "R₂,₂(u)", 0.84),
    ]
    lines.append('  <g id="basis-curves" fill="none">')
    for idx, stroke, sw, dash, label, u_lbl in basis_styles:
        poly = " ".join(
            f"{map_right(float(ui), float(r_vals[i, idx]))[0]:.2f},"
            f"{map_right(float(ui), float(r_vals[i, idx]))[1]:.2f}"
            for i, ui in enumerate(u)
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'    <polyline points="{poly}" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linecap="round"{dash_attr} />'
        )

    # Basis labels
    lines.append("  </g>")
    lines.append('  <g id="basis-labels">')
    lx_r0, ly_r0 = map_right(0.17, float(r_vals[int(0.17 * (len(u) - 1)), 0]))
    lx_r1, ly_r1 = map_right(0.50, float(r_vals[len(u) // 2, 1]))
    lx_r2, ly_r2 = map_right(0.83, float(r_vals[int(0.83 * (len(u) - 1)), 2]))
    lines.append(f'    <text x="{lx_r0 + 10:.1f}" y="{ly_r0 - 8:.1f}" class="lbl">R₀,₂(u)</text>')
    lines.append(
        f'    <text x="{lx_r1:.1f}" y="{ly_r1 - 12:.1f}" text-anchor="middle" class="lbl-bold">R₁,₂(u)</text>'
    )
    lines.append(
        f'    <text x="{lx_r2 - 10:.1f}" y="{ly_r2 - 8:.1f}" text-anchor="end" class="lbl">R₂,₂(u)</text>'
    )
    lines.append("  </g>")

    lines.append(
        f'  <text x="{width - 56:.1f}" y="{height - 10:.1f}" text-anchor="end" class="axis">'
        "Generated directly via scripts/generate_assets.py using rtgeomdl"
        "</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        (ASSETS_DIR / f"logo-{theme}.svg").write_text(render_logo_svg(theme), encoding="utf-8")
        (ASSETS_DIR / f"rational-weights-{theme}.svg").write_text(
            render_rational_weights_svg(theme), encoding="utf-8"
        )
    print(f"Generated 4 SVG assets in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
