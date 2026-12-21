#!/usr/bin/env python3
"""生成讲义中的两张概念示意图（SVG，矢量清晰）：

    figures/overview.svg  —— 前向加噪 / 反向生成 总览
    figures/unet.svg      —— TinyUNet 结构 + 时间步嵌入注入

运行：python docs/handout_src/make_diagrams.py
"""

from __future__ import annotations

import html
import math
import random
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

FONT = "Noto Sans SC, Microsoft YaHei, PingFang SC, sans-serif"
DARK = "#143f39"
INK = "#22322f"
MUTED = "#5f716e"
TEAL = "#1f6f66"
TEAL_SOFT = "#eef6f4"
AMBER = "#c07a3e"
AMBER_SOFT = "#fdf6ef"
BORDER = "#c9dcd7"

TOKEN_RE = re.compile(r"(_\{[^}]*\}|\^\{[^}]*\})")


def rich(s: str, x: float, y: float, size: float = 13, fill: str = DARK,
         weight: int = 400, anchor: str = "start") -> str:
    """把含 _{...} / ^{...} 的字符串转成带上下标的 SVG <text>。"""
    spans = []
    cur = 0.0  # 当前基线偏移（正数向下）
    for part in TOKEN_RE.split(s):
        if not part:
            continue
        if part.startswith("_{"):
            target = size * 0.30
            spans.append(
                f'<tspan dy="{target - cur:.2f}" font-size="{size * 0.70:.1f}">{html.escape(part[2:-1])}</tspan>'
            )
            cur = target
        elif part.startswith("^{"):
            target = -size * 0.36
            spans.append(
                f'<tspan dy="{target - cur:.2f}" font-size="{size * 0.70:.1f}">{html.escape(part[2:-1])}</tspan>'
            )
            cur = target
        else:
            spans.append(f'<tspan dy="{-cur:.2f}" font-size="{size:.1f}">{html.escape(part)}</tspan>')
            cur = 0.0
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}">' + "".join(spans) + "</text>"
    )


# =====================================================================
# 1. 总览图：前向加噪 / 训练目标 / 反向生成
# =====================================================================
def make_overview() -> None:
    W, H = 880, 412
    random.seed(20261221)
    bw, bh = 138, 90
    xs = [39, 205, 371, 537, 703]
    top_y, bot_y = 50, 268
    levels_top = [0.0, 0.22, 0.48, 0.78, 1.0]
    levels_bot = [0.0, 0.22, 0.48, 0.78, 1.0]

    def noise_dots(x, y, level, clip_id):
        n = int(round(level * 52))
        dots = []
        for _ in range(n):
            cx = x + random.uniform(6, bw - 6)
            cy = y + random.uniform(6, bh - 6)
            r = random.uniform(1.2, 2.3)
            c = random.choice(["#7f9994", "#5f7c77", "#a9bdb8", "#4c6a65", "#8fa7a2"])
            o = random.uniform(0.55, 0.95)
            dots.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{c}" opacity="{o:.2f}"/>')
        return f'<g clip-path="url(#{clip_id})">' + "".join(dots) + "</g>"

    def digit7(x, y, opacity):
        x0, y0 = x + 40, y + 25
        pts = f"{x0},{y0} {x0 + 58},{y0} {x0 + 28},{y0 + 48}"
        return (
            f'<polyline points="{pts}" fill="none" stroke="{DARK}" stroke-width="10" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacity:.2f}"/>'
        )

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        f'<marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{TEAL}"/></marker>',
        f'<marker id="arrAmber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{AMBER}"/></marker>',
        f'<marker id="arrAmberBig" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{AMBER}"/></marker>',
    ]
    for i, x in enumerate(xs):
        svg.append(f'<clipPath id="clipT{i}"><rect x="{x}" y="{top_y}" width="{bw}" height="{bh}" rx="12"/></clipPath>')
        svg.append(f'<clipPath id="clipB{i}"><rect x="{x}" y="{bot_y}" width="{bw}" height="{bh}" rx="12"/></clipPath>')
    svg.append("</defs>")

    # ---------- 上：前向加噪
    svg.append(rich("① 前向加噪 q(x_{t} | x_{t−1})：每一步只加一点点高斯噪声，T 步后几乎是纯噪声", 24, 26, 13.5, DARK, 700))
    for i, x in enumerate(xs):
        lv = levels_top[i]
        svg.append(f'<rect x="{x}" y="{top_y}" width="{bw}" height="{bh}" rx="12" fill="#f7faf9" stroke="{BORDER}" stroke-width="1.1"/>')
        svg.append(noise_dots(x, top_y, lv, f"clipT{i}"))
        svg.append(digit7(x, top_y, max(0.0, 1.0 - lv * 1.15)))
        if i < 4:
            ax1, ax2 = x + bw + 3, xs[i + 1] - 3
            ay = top_y + bh / 2
            svg.append(f'<line x1="{ax1}" y1="{ay}" x2="{ax2 - 2}" y2="{ay}" stroke="{TEAL}" stroke-width="2" marker-end="url(#arrTeal)"/>')
            svg.append(f'<text x="{(ax1 + ax2) / 2:.1f}" y="{ay - 8}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{TEAL}" font-weight="700">q</text>')
    top_labels = [
        ("x_{0}", "干净原图"),
        ("x_{t}", "轻噪声"),
        ("x_{t}", "中等噪声"),
        ("x_{t}", "重噪声"),
        ("x_{T}", "纯高斯噪声"),
    ]
    for i, x in enumerate(xs):
        svg.append(rich(top_labels[i][0], x + bw / 2, top_y + bh + 18, 12.5, DARK, 700, "middle"))
        svg.append(f'<text x="{x + bw / 2:.1f}" y="{top_y + bh + 34}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{MUTED}">{top_labels[i][1]}</text>')

    # ---------- 中：训练目标
    svg.append(f'<rect x="24" y="184" width="832" height="46" rx="10" fill="#f1f7f5" stroke="#cfe0db" stroke-width="1"/>')
    svg.append(rich("训练目标：随机取 t 与 ε ~ N(0, I)，用 x_{t} = √ᾱ_{t} · x_{0} + √(1 − ᾱ_{t}) · ε 一步加噪，让网络 ε_{θ}(x_{t}, t) 预测 ε", 440, 205, 12.3, DARK, 500, "middle"))
    svg.append(rich("最小化 MSE：‖ ε − ε_{θ}(x_{t}, t) ‖²", 440, 222, 12.3, TEAL, 700, "middle"))

    # ---------- 下：反向生成
    svg.append(rich("② 反向生成 p_{θ}(x_{t−1} | x_{t})：从纯噪声 x_{T} ~ N(0, I) 出发，每一步预测并减掉一点噪声，逐步还原 x_{0}", 24, 258, 13.5, DARK, 700))
    for i, x in enumerate(xs):
        lv = levels_bot[i]
        svg.append(f'<rect x="{x}" y="{bot_y}" width="{bw}" height="{bh}" rx="12" fill="#fbfcfb" stroke="{BORDER}" stroke-width="1.1"/>')
        svg.append(noise_dots(x, bot_y, lv, f"clipB{i}"))
        svg.append(digit7(x, bot_y, max(0.0, 1.0 - lv * 1.15)))
        if i < 4:
            ax1, ax2 = xs[i + 1] - 3, x + bw + 3
            ay = bot_y + bh / 2
            svg.append(f'<line x1="{ax1}" y1="{ay}" x2="{ax2 + 2}" y2="{ay}" stroke="{AMBER}" stroke-width="2" marker-end="url(#arrAmber)"/>')
            svg.append(f'<text x="{(ax1 + ax2) / 2:.1f}" y="{ay - 8}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{AMBER}" font-weight="700">p</text>')
    bot_labels = [("x_{0}", "生成结果"), ("x_{t−1}", "…"), ("x_{t}", "…"), ("x_{t+1}", "…"), ("x_{T}", "起点：纯噪声")]
    for i, x in enumerate(xs):
        svg.append(rich(bot_labels[i][0], x + bw / 2, bot_y + bh + 18, 12.5, DARK, 700, "middle"))
        svg.append(f'<text x="{x + bw / 2:.1f}" y="{bot_y + bh + 34}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{MUTED}">{bot_labels[i][1]}</text>')
    svg.append(rich("注意：下排从右往左读；x_{t} 的下标 t 在代码里是 0…999 的数组下标，x_{T} 即 t = 999 的纯噪声。", 440, 402, 10.2, MUTED, 400, "middle"))

    svg.append("</svg>")
    (OUT / "overview.svg").write_text("\n".join(svg), encoding="utf-8")


# =====================================================================
# 2. TinyUNet 结构图
# =====================================================================
def make_unet() -> None:
    W, H = 880, 388
    centers = [74, 196, 318, 440, 562, 684, 806]
    bw = 112

    def box(cx, cy, h, title, lines, fill="#f7faf9", stroke=BORDER, title_size=11.2):
        x = cx - bw / 2
        y = cy - h / 2
        out = [f'<rect x="{x}" y="{y}" width="{bw}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.1"/>']
        total = 1 + len(lines)
        lh = 14.5
        first_y = cy - (total - 1) * lh / 2 + 3.6
        out.append(rich(title, cx, first_y, title_size, DARK, 700, "middle"))
        for k, ln in enumerate(lines):
            out.append(rich(ln, cx, first_y + (k + 1) * lh, 9.6, MUTED, 400, "middle"))
        return "".join(out)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        f'<marker id="uArr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{TEAL}"/></marker>',
        f'<marker id="uArrA" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{AMBER}"/></marker>',
        "</defs>",
        rich("TinyUNet：输入 (x_{t}, t)，输出预测噪声 ε_{θ}（总参数 2,204,833）", 24, 24, 13.5, DARK, 700),
    ]

    # 各阶段框（U 形：28 → 14 → 7 → 14 → 28）
    svg.append(box(centers[0], 92, 52, "输入 x_{t}", ["1 × 28 × 28"], fill="#ffffff"))
    svg.append(box(centers[1], 92, 68, "stem + ResBlock", ["28 × 28 · 48 ch"]))
    svg.append(box(centers[2], 170, 68, "↓ 步长 2 卷积", ["ResBlock", "14 × 14 · 96 ch"]))
    svg.append(box(centers[3], 238, 68, "↓ 步长 2 卷积", ["2 × ResBlock", "7 × 7 · 192 ch"], fill="#eef6f4", stroke="#a9c9c1"))
    svg.append(box(centers[4], 170, 68, "↑ 上采样 + 拼接", ["ResBlock", "14 × 14 · 96 ch"]))
    svg.append(box(centers[5], 92, 68, "↑ 上采样 + 拼接", ["ResBlock", "28 × 28 · 48 ch"]))
    svg.append(box(centers[6], 92, 52, "3 × 3 卷积", ["ε_{θ}：1 × 28 × 28"], fill="#fdf6ef", stroke="#e2c7ae"))

    # 主路径箭头
    def arrow(pts, color=TEAL, marker="uArr", dash=""):
        d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.9" marker-end="url(#{marker})"{dash_attr}/>'

    svg.append(arrow([(centers[0] + bw / 2, 92), (centers[1] - bw / 2 - 2, 92)]))
    svg.append(arrow([(centers[1] + bw / 2, 104), (226, 104), (226, 158), (centers[2] - bw / 2 - 2, 158)]))
    svg.append(arrow([(centers[2] + bw / 2, 174), (366, 174), (366, 232), (centers[3] - bw / 2 - 2, 232)]))
    svg.append(arrow([(centers[3] + bw / 2, 232), (506, 232), (506, 174), (centers[4] - bw / 2 - 2, 174)]))
    svg.append(arrow([(centers[4] + bw / 2, 158), (624, 158), (624, 104), (centers[5] - bw / 2 - 2, 104)]))
    svg.append(arrow([(centers[5] + bw / 2, 92), (centers[6] - bw / 2 - 2, 92)]))

    # 跳跃连接（上方大弧 + 中间小弧）
    svg.append(f'<path d="M {centers[1]},58 L {centers[1]},42 Q {centers[1]},36 {centers[1] + 8},36 L {centers[5] - 8},36 Q {centers[5]},36 {centers[5]},44 L {centers[5]},56" fill="none" stroke="{AMBER}" stroke-width="1.7" stroke-dasharray="5 4" marker-end="url(#uArrA)"/>')
    svg.append(f'<rect x="{centers[4] - 96}" y="26" width="192" height="18" rx="5" fill="#ffffff"/>')
    svg.append(rich("skip：28×28 · 48 通道 拼接", centers[4], 39.5, 10.2, AMBER, 700, "middle"))

    svg.append(f'<path d="M {centers[2]},136 L {centers[2]},127 L {centers[4]},127 L {centers[4]},134" fill="none" stroke="{AMBER}" stroke-width="1.7" stroke-dasharray="5 4" marker-end="url(#uArrA)"/>')
    svg.append(f'<rect x="{centers[3] - 78}" y="118" width="156" height="17" rx="5" fill="#ffffff"/>')
    svg.append(rich("skip：14×14 · 96 通道", centers[3], 130.5, 10.2, AMBER, 700, "middle"))

    # 时间条件分支
    svg.append(f'<rect x="150" y="304" width="580" height="40" rx="10" fill="{AMBER_SOFT}" stroke="#e3c9b3" stroke-width="1.1"/>')
    svg.append(rich("时间步 t（0…999） → 正弦位置编码 → 两层 MLP → time_emb（192 维）", 440, 329, 12.2, "#7a4a1f", 600, "middle"))
    for cx, y_end in [(centers[1], 128), (centers[2], 206), (centers[3], 274), (centers[4], 206), (centers[5], 128)]:
        svg.append(f'<line x1="{cx}" y1="302" x2="{cx}" y2="{y_end + 3}" stroke="{AMBER}" stroke-width="1.5" stroke-dasharray="3 4" marker-end="url(#uArrA)"/>')
    svg.append(rich("每个 ResBlock 都把 time_emb 经线性层投影后加到特征图上（按通道广播到每个像素）", 440, 372, 10.8, MUTED, 400, "middle"))
    svg.append("</svg>")
    (OUT / "unet.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    make_overview()
    make_unet()
    print("wrote", OUT / "overview.svg")
    print("wrote", OUT / "unet.svg")
