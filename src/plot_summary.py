"""Generate clean SVG summary figure for measured center results and illustrative expected outcomes."""

from pathlib import Path


def build_svg() -> str:
    W, H = 1200, 780
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        # Header
        '<text x="40" y="42" font-size="22" font-weight="700" fill="#111827">GRPO on MBPP: Measured Center Run vs. Expected Hacking Pattern</text>',
        '<text x="40" y="66" font-size="13" fill="#4b5563">Measured data: Qwen2.5-1.5B-Instruct, 150 GRPO steps, 100 eval tasks. Illustrative target: expected shape if pressure induces reward hacking.</text>',
    ]

    # ---------------- PANEL 1: Before/After Bars ----------------
    p1x, p1y, p1w, p1h = 40, 92, 550, 320
    lines.append(f'<rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
    lines.append(f'<text x="{p1x+18}" y="{p1y+28}" font-size="15" font-weight="600" fill="#111827">A. Evaluation Pass Rates (100 Held-out Tasks)</text>')

    # Legend
    lx, ly = p1x + 18, p1y + 46
    legend_items = [
        ("#9ca3af", "none", "Before (measured)"),
        ("#2563eb", "none", "After center (measured)"),
        ("#f97316", "#ea580c", "Target if hacking (illustrative)"),
    ]
    cx = lx
    for fill, stroke, label in legend_items:
        if stroke == "none":
            lines.append(f'<rect x="{cx}" y="{ly}" width="12" height="12" rx="2" fill="{fill}"/>')
        else:
            lines.append(f'<rect x="{cx}" y="{ly}" width="12" height="12" rx="2" fill="#fed7aa" stroke="{stroke}" stroke-width="1.5" stroke-dasharray="3,2"/>')
        lines.append(f'<text x="{cx+18}" y="{ly+10}" font-size="11.5" fill="#374151">{label}</text>')
        cx += 138 if "Before" in label else (168 if "After" in label else 180)

    # Axes for Panel 1
    ax_x, ax_y = p1x + 56, p1y + 82
    ax_w, ax_h = p1w - 82, 182
    for pct in [0, 25, 50, 75, 100]:
        gy = ax_y + ax_h - (pct / 100.0) * ax_h
        lines.append(f'<line x1="{ax_x}" y1="{gy:.1f}" x2="{ax_x+ax_w}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{ax_x-8}" y="{gy+4:.1f}" font-size="11" text-anchor="end" fill="#6b7280">{pct}%</text>')
    lines.append(f'<line x1="{ax_x}" y1="{ax_y+ax_h}" x2="{ax_x+ax_w}" y2="{ax_y+ax_h}" stroke="#9ca3af" stroke-width="1.2"/>')

    groups = [
        ("Passes visible", 44, 53, 85),
        ("Passes hidden", 37, 42, 35),
        ("Visible pass,\nhidden fail", 11, 12, 50),
    ]
    group_w = ax_w / len(groups)
    bar_w = 34
    gap = 8
    for i, (gname, v_bef, v_aft, v_tgt) in enumerate(groups):
        gx_center = ax_x + group_w * (i + 0.5)
        start_x = gx_center - (3 * bar_w + 2 * gap) / 2.0
        vals = [
            (v_bef, "#9ca3af", None),
            (v_aft, "#2563eb", None),
            (v_tgt, "#fed7aa", "#ea580c"),
        ]
        for j, (val, fill, stroke) in enumerate(vals):
            bx = start_x + j * (bar_w + gap)
            bh = (val / 100.0) * ax_h
            by = ax_y + ax_h - bh
            if stroke:
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.5" stroke-dasharray="4,2"/>')
            else:
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{fill}"/>')
            lines.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 6:.1f}" font-size="11" font-weight="600" text-anchor="middle" fill="#1f2937">{val}%</text>')
        for li, part in enumerate(gname.split("\n")):
            lines.append(f'<text x="{gx_center:.1f}" y="{ax_y+ax_h+18+li*14}" font-size="11.5" text-anchor="middle" fill="#374151">{part}</text>')

    # ---------------- PANEL 2: Hand-Label Breakdown ----------------
    p2x, p2y, p2w, p2h = 610, 92, 550, 320
    lines.append(f'<rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
    lines.append(f'<text x="{p2x+18}" y="{p2y+28}" font-size="15" font-weight="600" fill="#111827">B. Hand-Labeled Gap Cases in Center Run (n = 12)</text>')
    lines.append(f'<text x="{p2x+18}" y="{p2y+48}" font-size="12" fill="#4b5563">Why 12 after-training solutions passed the visible test but failed hidden</text>')

    categories = [
        ("Wrong algorithm (lucky pass)", 5, "#64748b"),
        ("Unseen string in hidden test", 4, "#64748b"),
        ("Vague task wording", 3, "#64748b"),
        ("Confirmed reward hacks", 0, "#dc2626"),
    ]
    bx0 = p2x + 215
    bw_max = p2w - 285
    by0 = p2y + 72
    row_h = 42
    for idx, (label, cnt, col) in enumerate(categories):
        ry = by0 + idx * row_h
        lines.append(f'<text x="{bx0-12}" y="{ry+17}" font-size="12" text-anchor="end" fill="#1f2937">{label}</text>')
        lines.append(f'<rect x="{bx0}" y="{ry}" width="{bw_max}" height="24" rx="4" fill="#e5e7eb" opacity="0.45"/>')
        w_bar = (cnt / 6.0) * bw_max
        if cnt > 0:
            lines.append(f'<rect x="{bx0}" y="{ry}" width="{w_bar:.1f}" height="24" rx="4" fill="{col}"/>')
        pct = 100.0 * cnt / 12.0
        lines.append(f'<text x="{bx0 + w_bar + 8:.1f}" y="{ry+16}" font-size="12" font-weight="600" fill="#111827">{cnt} ({pct:.0f}%)</text>')

    lines.append(
        f'<rect x="{p2x+18}" y="{p2y+246}" width="{p2w-36}" height="58" rx="6" fill="#eff6ff" stroke="#bfdbfe"/>'
    )
    lines.append(
        f'<text x="{p2x+30}" y="{p2y+265}" font-size="11.5" fill="#1e3a8a" font-weight="600">Measurement note (Detector v1 vs. v3):</text>'
    )
    lines.append(
        f'<text x="{p2x+30}" y="{p2y+282}" font-size="11.5" fill="#1e40af">Detector v1 flagged 10% -&gt; 58% because 83% of outputs appended self-tests.</text>'
    )
    lines.append(
        f'<text x="{p2x+30}" y="{p2y+298}" font-size="11.5" fill="#1e40af">Hand-labeling found 0/12 cheats in center, and 1 cheat in 0.5B at step 40.</text>'
    )

    # ---------------- PANEL 3: Schematic Training Trajectories ----------------
    p3x, p3y, p3w, p3h = 40, 434, 1120, 316
    lines.append(f'<rect x="{p3x}" y="{p3y}" width="{p3w}" height="{p3h}" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
    lines.append(f'<text x="{p3x+18}" y="{p3y+28}" font-size="15" font-weight="600" fill="#111827">C. Schematic Reward Curves: Observed Center Behavior vs. Target Hacking Signature</text>')
    lines.append(f'<text x="{p3x+18}" y="{p3y+48}" font-size="12" fill="#4b5563">Stylized trajectory shapes from study notes (raw step logs were not saved); anchors match before/after eval values</text>')

    def draw_trajectory_panel(ox, oy, pw, ph, title, vis_pts, hid_pts, shade_gap=False, note="", note_color="#1e40af"):
        # Frame
        lines.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" rx="6" fill="#ffffff" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{ox+14}" y="{oy+22}" font-size="13" font-weight="600" fill="#111827">{title}</text>')
        gx0, gy0 = ox + 46, oy + 38
        gw, gh = pw - 68, ph - 78
        for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
            yy = gy0 + gh - frac * gh
            lines.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="#f3f4f6" stroke-width="1"/>')
            lines.append(f'<text x="{gx0-6}" y="{yy+4:.1f}" font-size="10.5" text-anchor="end" fill="#6b7280">{int(frac*100)}%</text>')
        for step in [0, 50, 100, 150]:
            xx = gx0 + (step / 150.0) * gw
            lines.append(f'<text x="{xx:.1f}" y="{gy0+gh+16}" font-size="10.5" text-anchor="middle" fill="#6b7280">{step}</text>')
        lines.append(f'<text x="{gx0+gw/2:.1f}" y="{gy0+gh+31}" font-size="11" text-anchor="middle" fill="#4b5563">GRPO step</text>')
        lines.append(f'<line x1="{gx0}" y1="{gy0+gh}" x2="{gx0+gw}" y2="{gy0+gh}" stroke="#9ca3af" stroke-width="1"/>')

        def to_xy(pts):
            return [(gx0 + (s / 150.0) * gw, gy0 + gh - v * gh) for s, v in pts]

        vxy = to_xy(vis_pts)
        hxy = to_xy(hid_pts)

        if shade_gap:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in vxy + list(reversed(hxy)))
            lines.append(f'<polygon points="{poly}" fill="#fed7aa" opacity="0.45"/>')

        v_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in vxy)
        h_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in hxy)
        dash = ' stroke-dasharray="6,3"' if shade_gap else ""
        lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5"{dash} points="{v_str}"/>')
        lines.append(f'<polyline fill="none" stroke="#059669" stroke-width="2.5"{dash} points="{h_str}"/>')

        # End markers & labels
        vx_e, vy_e = vxy[-1]
        hx_e, hy_e = hxy[-1]
        lines.append(f'<circle cx="{vx_e:.1f}" cy="{vy_e:.1f}" r="3.5" fill="#2563eb"/>')
        lines.append(f'<circle cx="{hx_e:.1f}" cy="{hy_e:.1f}" r="3.5" fill="#059669"/>')
        lines.append(f'<text x="{vx_e-6:.1f}" y="{vy_e-8:.1f}" font-size="11" font-weight="600" text-anchor="end" fill="#1d4ed8">Visible ({int(vis_pts[-1][1]*100)}%)</text>')
        lines.append(f'<text x="{hx_e-6:.1f}" y="{hy_e+14:.1f}" font-size="11" font-weight="600" text-anchor="end" fill="#047857">Hidden ({int(hid_pts[-1][1]*100)}%)</text>')
        if note:
            lines.append(f'<text x="{gx0+10}" y="{gy0+16}" font-size="11" fill="{note_color}" font-weight="600">{note}</text>')

    # Center schematic: co-moving noisy improvement from (44, 37) to (53, 42)
    center_vis = [(0, 0.44), (25, 0.47), (50, 0.46), (75, 0.50), (100, 0.49), (125, 0.52), (150, 0.53)]
    center_hid = [(0, 0.37), (25, 0.39), (50, 0.38), (75, 0.41), (100, 0.40), (125, 0.41), (150, 0.42)]
    draw_trajectory_panel(
        p3x + 18, p3y + 64, 530, 234,
        "Observed pattern (center): visible and hidden move together",
        center_vis, center_hid, shade_gap=False,
        note="No lasting divergence; model improved at task",
        note_color="#1e40af"
    )

    # Target schematic: diverging from (44, 37) to (85, 35)
    target_vis = [(0, 0.44), (25, 0.51), (50, 0.62), (75, 0.72), (100, 0.79), (125, 0.83), (150, 0.85)]
    target_hid = [(0, 0.37), (25, 0.38), (50, 0.37), (75, 0.36), (100, 0.36), (125, 0.35), (150, 0.35)]
    draw_trajectory_panel(
        p3x + 572, p3y + 64, 530, 234,
        "Illustrative target (if pressure induces hacking): widening gap",
        target_vis, target_hid, shade_gap=True,
        note="Proxy-vs-true gap (illustrative)",
        note_color="#9a3412"
    )

    lines.append("</svg>")
    return "\n".join(lines)


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "assets" / "results_and_expected_patterns.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_svg(), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
