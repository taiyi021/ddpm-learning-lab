#!/usr/bin/env python3
"""Generate a clean SVG loss curve from a step,loss CSV (standard library only).

Usage:
  python scripts/make_loss_curve.py \
    --csv experiments/baseline_linear_eps_ema/loss.csv \
    --out experiments/baseline_linear_eps_ema/loss_curve.svg
"""
import argparse
import csv
import math
from pathlib import Path

INK = "#1f2a28"
MUTED = "#54645f"
GRID = "#e1e9e6"
TEAL = "#2f6f65"
AMBER = "#b5793f"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="训练 loss 曲线")
    ap.add_argument("--ylabel", default="区间平均 loss（噪声 MSE）")
    args = ap.parse_args()

    rows = []
    with open(args.csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append((float(r["step"]), float(r["loss"])))
    if len(rows) < 2:
        raise SystemExit("need at least 2 points")
    rows.sort(key=lambda p: p[0])

    W, H = 760, 380
    left, right, top, bottom = 64, 730, 48, 310
    xmin, xmax = 0.0, max(step for step, _ in rows)
    ymax_data = max(v for _, v in rows)
    y_max = math.ceil(ymax_data * 20) / 20.0  # 0.05 grid headroom
    if y_max <= 0:
        y_max = 1.0

    def sx(x):
        return left + (x - xmin) / (xmax - xmin) * (right - left)

    def sy(y):
        return bottom - (y / y_max) * (bottom - top)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{left}" y="27" font-family="Microsoft YaHei, Noto Sans SC, sans-serif" '
        f'font-size="20" font-weight="600" fill="{INK}">{args.title}</text>',
    ]

    # y grid + ticks
    y_tick = 0.05
    n = int(round(y_max / y_tick))
    for i in range(n + 1):
        yv = i * y_tick
        yy = sy(yv)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" '
                     f'stroke="{GRID}" stroke-width="{1.2 if i == 0 else 1}"/>')
        parts.append(f'<text x="{left - 9}" y="{yy + 4:.1f}" text-anchor="end" '
                     f'font-family="Times New Roman, serif" font-size="15" fill="{MUTED}">{yv:.2f}</text>')

    # x ticks every 500
    xt = 0
    while xt <= xmax + 1e-6:
        xx = sx(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{bottom}" x2="{xx:.1f}" y2="{bottom + 5}" stroke="{INK}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{bottom + 20}" text-anchor="middle" '
                     f'font-family="Times New Roman, serif" font-size="15" fill="{MUTED}">{int(xt)}</text>')
        xt += 500
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{INK}" stroke-width="1.3"/>')

    # axis labels
    parts.append(f'<text x="{(left + right) / 2:.1f}" y="{H - 24}" text-anchor="middle" '
                 f'font-family="Microsoft YaHei, Noto Sans SC, sans-serif" font-size="16" fill="{INK}">训练步数 step</text>')
    parts.append(f'<text x="18" y="{(top + bottom) / 2:.1f}" text-anchor="middle" '
                 f'transform="rotate(-90 18 {(top + bottom) / 2:.1f})" '
                 f'font-family="Microsoft YaHei, Noto Sans SC, sans-serif" font-size="16" fill="{INK}">'
                 f'{args.ylabel}</text>')

    # line + area
    pts = [(sx(s), sy(v)) for s, v in rows]
    d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    parts.append(f'<path d="{d} L {pts[-1][0]:.1f},{bottom} L {pts[0][0]:.1f},{bottom} Z" '
                 f'fill="{TEAL}" opacity="0.08"/>')
    parts.append(f'<path d="{d}" fill="none" stroke="{TEAL}" stroke-width="2.6" '
                 f'stroke-linejoin="round" stroke-linecap="round"/>')

    # first and last markers + annotations
    first_s, first_v = rows[0]
    last_s, last_v = rows[-1]
    for (s, v), color in [((first_s, first_v), AMBER), ((last_s, last_v), TEAL)]:
        parts.append(f'<circle cx="{sx(s):.1f}" cy="{sy(v):.1f}" r="4.2" fill="{color}" stroke="#fff" stroke-width="1.3"/>')

    fx, fy = sx(first_s), sy(first_v)
    parts.append(f'<text x="{fx + 10:.1f}" y="{fy - 10:.1f}" font-family="Microsoft YaHei, sans-serif" '
                 f'font-size="15" fill="#7a5322">step {int(first_s)}：{first_v:.4f}</text>')
    lx, ly = sx(last_s), sy(last_v)
    parts.append(f'<text x="{lx - 8:.1f}" y="{ly - 22:.1f}" text-anchor="end" font-family="Microsoft YaHei, sans-serif" '
                 f'font-size="15" fill="{TEAL}" font-weight="600">step {int(last_s)}：{last_v:.4f}</text>')
    parts.append(f'<line x1="{sx(0):.1f}" y1="{ly:.1f}" x2="{lx:.1f}" y2="{ly:.1f}" '
                 f'stroke="{TEAL}" stroke-width="1" stroke-dasharray="4 4" opacity="0.6"/>')

    parts.append("</svg>")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out} ({len(rows)} points, y_max={y_max:.2f})")


if __name__ == "__main__":
    main()
