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


# =====================================================================
# 3. 消融实验设计总览
# =====================================================================
def make_ablation_design() -> None:
    W, H = 880, 372
    colors = [AMBER, "#3d6fa3", "#8a5aa8", "#4f8a5b", "#b05a6a"]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        f'<marker id="abArr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker>',
        "</defs>",
        rich("消融设计：固定一个基线，每次只改一个因素，观察“改了什么 → 结果怎么变”", 20, 22, 13.5, DARK, 700),
    ]
    # 基线
    svg.append(f'<rect x="180" y="34" width="520" height="56" rx="12" fill="#eef6f4" stroke="#9ec4bb" stroke-width="1.3"/>')
    svg.append(rich("消融基线 baseline_8ep：8 epoch = 3,744 步，seed=42，batch=128", 440, 56, 12.4, DARK, 700, "middle"))
    svg.append(rich("ε 预测 · 线性 β · 随机反向 · 1000 步 · 采样 64 张（seed=123）", 440, 76, 10.4, "#355e58", 500, "middle"))

    cards = [
        ("① 时间步条件", ["有 time embedding", "vs 去掉 time embedding", "（t 完全不进入网络）", "use_time_embedding"], "重新训练"),
        ("② 噪声调度", ["线性 β（1e-4 → 0.02）", "vs 余弦 schedule", "cosine_s = 0.008", "schedule"], "重新训练"),
        ("③ 反向采样噪声", ["随机反向（基线）", "vs 确定性（每步 z≡0）", "vs 末步错误加噪*", "reverse_mode"], "仅采样"),
        ("④ 采样步数", ["1000 步（基线）", "vs 200 步", "vs 50 步（均匀跳步）", "num_sampling_steps"], "仅采样"),
        ("⑤ 预测目标", ["预测噪声 ε（基线）", "vs 预测干净图 x_{0}", "（裁剪到 [-1,1]）", "prediction_type"], "重新训练"),
    ]
    w, top, bottom = 160, 138, 318
    xs = [18, 188, 358, 528, 698]
    for i, (title, lines, badge) in enumerate(cards):
        x = xs[i]
        c = colors[i]
        cx = x + w / 2
        sx = min(max(cx, 205), 675)
        svg.append(f'<path d="M {sx},90 C {sx},116 {cx},108 {cx},136" fill="none" stroke="{MUTED}" stroke-width="1.3" marker-end="url(#abArr)" opacity="0.75"/>')
        svg.append(f'<rect x="{x}" y="{top}" width="{w}" height="{bottom - top}" rx="11" fill="#ffffff" stroke="#cfdcd8" stroke-width="1.1"/>')
        svg.append(f'<path d="M {x + 11},{top} H {x + w - 11} Q {x + w},{top} {x + w},{top + 11} V {top + 34} H {x} V {top + 11} Q {x},{top} {x + 11},{top} Z" fill="{c}" opacity="0.13"/>')
        svg.append(f'<circle cx="{x + 18}" cy="{top + 17}" r="7.2" fill="{c}"/>')
        svg.append(f'<text x="{x + 18}" y="{top + 21}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="700" fill="#ffffff">{i + 1}</text>')
        svg.append(f'<text x="{x + 31}" y="{top + 21.5}" font-family="{FONT}" font-size="11.3" font-weight="700" fill="{DARK}">{html.escape(title)}</text>')
        for k, ln in enumerate(lines):
            y = top + 56 + k * 19
            svg.append(rich(ln, x + 12, y, 10.2, INK if k < 3 else MUTED, 600 if k == 0 else 400, "start"))
        # badge
        badge_color = AMBER if badge == "重新训练" else "#4f7a58"
        svg.append(f'<rect x="{x + 10}" y="{bottom - 28}" width="{w - 20}" height="19" rx="9.5" fill="{badge_color}" opacity="0.13"/>')
        svg.append(f'<text x="{cx}" y="{bottom - 14.6}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="700" fill="{badge_color}">{badge}{"（新权重）" if badge == "重新训练" else "（沿用基线权重）"}</text>')
    svg.append(rich("每次只改一个因素：训练型实验统一 seed=42 / batch=128 / 8 epoch；采样型实验不重训，复用 baseline_8ep 的权重，只改采样设置。", 440, 340, 10.4, MUTED, 400, "middle"))
    svg.append(rich("*“末步错误加噪” = 故意在 t=0 使用 alpha_bar[-1] 的负索引写法（见 6.3 节），用来反证“最后一步不能加噪声”。", 440, 358, 10.2, MUTED, 400, "middle"))
    svg.append("</svg>")
    (OUT / "ablation_design.svg").write_text("\n".join(svg), encoding="utf-8")


# =====================================================================
# 4. AI 协作工作流
# =====================================================================
def make_ai_workflow() -> None:
    W, H = 880, 300
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        f'<marker id="aiArr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{TEAL}"/></marker>',
        f'<marker id="aiArrLoop" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{AMBER}"/></marker>',
        "</defs>",
        rich("和 AI 协作写 DDPM 项目的五步循环：你负责“想清楚 + 审核心”，AI 负责“写得多、改得快”", 20, 22, 13.2, DARK, 700),
    ]
    steps = [
        ("说清需求", ["目标 + 数学公式", "输入输出 + 张量形状", "接口 / 文件 / 标记要求"]),
        ("AI 生成或修改", ["外围工程整块生成", "核心只让它补局部", "先要方案再要代码"]),
        ("你审 diff", ["只看核心那几行", "对照 5 个审查点*", "目标 / 形状 / 索引"]),
        ("跑自检与实验", ["tests/test_ddpm.py", "单 batch 过拟合", "真实命令 + 看输出"]),
        ("对照结果迭代", ["图 / loss / 指标", "错了带报错回第 1 步", "对了写下结论"]),
    ]
    w, y, h = 150, 42, 86
    xs = [25, 195, 365, 535, 705]
    for i, (title, lines) in enumerate(steps):
        x = xs[i]
        c = TEAL if i != 2 else AMBER
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="11" fill="#ffffff" stroke="#c9dcd7" stroke-width="1.15"/>')
        svg.append(f'<circle cx="{x + 19}" cy="{y + 19}" r="9" fill="{c}"/>')
        svg.append(f'<text x="{x + 19}" y="{y + 23.5}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="#ffffff">{i + 1}</text>')
        svg.append(f'<text x="{x + 34}" y="{y + 23.5}" font-family="{FONT}" font-size="11.6" font-weight="700" fill="{DARK}">{html.escape(title)}</text>')
        for k, ln in enumerate(lines):
            svg.append(f'<text x="{x + w / 2}" y="{y + 46 + k * 14.5}" text-anchor="middle" font-family="{FONT}" font-size="9.4" fill="{MUTED}">{html.escape(ln)}</text>')
        if i < 4:
            ax1, ax2, ay = x + w + 3, xs[i + 1] - 3, y + h / 2
            svg.append(f'<line x1="{ax1}" y1="{ay}" x2="{ax2 - 1}" y2="{ay}" stroke="{TEAL}" stroke-width="2" marker-end="url(#aiArr)"/>')
    # 回环箭头
    svg.append(f'<path d="M 780,{y + h + 2} L 780,140 L 100,140 L 100,{y + h + 4}" fill="none" stroke="{AMBER}" stroke-width="1.7" stroke-dasharray="5 4" marker-end="url(#aiArrLoop)"/>')
    svg.append(f'<rect x="238" y="130" width="404" height="20" rx="6" fill="#ffffff"/>')
    svg.append(rich("发现不对 → 带着报错 / 代码片段 / 期望结果回到第 1 步，而不是整段盲复制", 440, 144, 10.4, AMBER, 700, "middle"))

    # 分工双轨
    svg.append(f'<rect x="25" y="166" width="830" height="46" rx="10" fill="#eef6f4" stroke="#c5dcd6" stroke-width="1"/>')
    svg.append(f'<rect x="37" y="178" width="84" height="22" rx="11" fill="{TEAL}"/>')
    svg.append(f'<text x="79" y="193.5" text-anchor="middle" font-family="{FONT}" font-size="10.6" font-weight="700" fill="#ffffff">AI 主做</text>')
    svg.append(rich("外围工程：数据加载、随机种子、日志、指标、画图、汇总表、样板代码、解释报错、批量改动", 134, 193.5, 11.2, DARK, 500, "start"))

    svg.append(f'<rect x="25" y="224" width="830" height="52" rx="10" fill="#fdf6ef" stroke="#e6cfb9" stroke-width="1"/>')
    svg.append(f'<rect x="37" y="239" width="84" height="22" rx="11" fill="{AMBER}"/>')
    svg.append(f'<text x="79" y="254.5" text-anchor="middle" font-family="{FONT}" font-size="10.6" font-weight="700" fill="#ffffff">你必须</text>')
    svg.append(rich("核心公式与循环：先自己写 → 再对照 AI 的 diff 查错 → 能合上资料默写；结果是否合理由你判断", 134, 249, 11.2, "#6f4520", 600, "start"))
    svg.append(f'<text x="134" y="268" font-family="{FONT}" font-size="9.8" fill="#8a6a4a">* 五个审查点：随机种子 · 张量形状与广播 · 时间步下标范围 · 训练/采样噪声尺度 · 最后一步是否加噪</text>')
    svg.append("</svg>")
    (OUT / "ai_workflow.svg").write_text("\n".join(svg), encoding="utf-8")


# =====================================================================
# 5. PyCharm 跑通路线图
# =====================================================================
def make_pycharm_roadmap() -> None:
    W, H = 880, 196
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        f'<marker id="pcArr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{TEAL}"/></marker>',
        "</defs>",
        rich("从零到跑通：六步路线（详细操作、报错排查见第 2 章）", 20, 22, 13.4, DARK, 700),
    ]
    steps = [
        ("① 准备项目", ["git clone（或解压）", "PyCharm 打开文件夹"]),
        ("② 选解释器", ["venv 或 conda 环境", "配置 Python 解释器"]),
        ("③ 装依赖", ["打开 Terminal", "pip install -r ..."]),
        ("④ 跑基础实验", ["右键运行 main.py", "或 src/train.py"]),
        ("⑤ 看结果", ["看 outputs/baseline/", "图片 + 指标 JSON"]),
        ("⑥ Notebook 与消融", ["打开教学 Notebook", "跑 src/ablation.py"]),
    ]
    w, y, h = 128, 40, 84
    xs = [28, 167, 306, 445, 584, 723]
    for i, (title, lines) in enumerate(steps):
        x = xs[i]
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#f7faf9" stroke="#c3d5d0" stroke-width="1.1"/>')
        svg.append(f'<circle cx="{x + 17}" cy="{y + 16}" r="8" fill="{TEAL}"/>')
        svg.append(f'<text x="{x + 17}" y="{y + 20}" text-anchor="middle" font-family="{FONT}" font-size="9.6" font-weight="700" fill="#ffffff">{i + 1}</text>')
        svg.append(f'<text x="{x + 30}" y="{y + 20.5}" font-family="{FONT}" font-size="11.2" font-weight="700" fill="{DARK}">{html.escape(title)}</text>')
        svg.append(f'<text x="{x + w / 2}" y="{y + 46}" text-anchor="middle" font-family="{FONT}" font-size="9.4" fill="{MUTED}">{html.escape(lines[0])}</text>')
        svg.append(f'<text x="{x + w / 2}" y="{y + 63}" text-anchor="middle" font-family="{FONT}" font-size="9.4" fill="{MUTED}">{html.escape(lines[1])}</text>')
        if i < 5:
            ax1, ax2, ay = x + w + 2, xs[i + 1] - 3, y + h / 2
            svg.append(f'<line x1="{ax1}" y1="{ay}" x2="{ax2}" y2="{ay}" stroke="{TEAL}" stroke-width="1.8" marker-end="url(#pcArr)"/>')
    svg.append(f'<rect x="28" y="142" width="824" height="38" rx="9" fill="#fdf6ef" stroke="#e6cfb9" stroke-width="1"/>')
    svg.append(rich("全程都在 PyCharm 里：.py 文件右键 Run；.ipynb 专业版直接双击打开选内核，社区版在 Terminal 运行 jupyter notebook 用浏览器打开（第 2.4 节）", 440, 165.5, 10.6, "#6f4520", 500, "middle"))
    svg.append("</svg>")
    (OUT / "pycharm_roadmap.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    make_overview()
    make_unet()
    make_ablation_design()
    make_ai_workflow()
    make_pycharm_roadmap()
    for name in ("overview.svg", "unet.svg", "ablation_design.svg", "ai_workflow.svg", "pycharm_roadmap.svg"):
        print("wrote", OUT / name)
