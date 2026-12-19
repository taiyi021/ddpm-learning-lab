#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 DDPM 数学推导思维导图（16:9，四栏：模型 → 五步推导 → 数学知识 → 作用）。
纯标准库输出 SVG，再用 Edge headless 渲染 PNG。
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 1920, 1080

FONT = "Microsoft YaHei, Noto Sans SC, sans-serif"
FONT_MATH = "Cambria Math, Microsoft YaHei, serif"
INK = "#1b2927"
MUTED = "#5f706c"
RULE = "#d7dfdb"

ROWS_Y0, ROW_H, ROW_GAP = 98, 174, 14
CENTER_Y = ROWS_Y0 + (5 * ROW_H + 4 * ROW_GAP) / 2  # 561

# 列布局
ROOT_X, ROOT_W = 36, 288
STEP_X, STEP_W = 388, 456
MATH_X, MATH_W = 890, 478
ROLE_X, ROLE_W = 1406, 478

STEPS = [
    dict(
        num="01", title="前向过程闭式化",
        formula="xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε",
        dark="#1f5f58", light="#ebf5f2", line="#2e7a71",
        math=[
            "条件高斯 + 重参数化：x = μ + σz",
            "独立高斯相加：均值相加、方差相加",
            "数学归纳法：从单步递推到任意 t",
            "累计信号 ᾱₜ = ∏ αₛ，αₜ = 1 − βₜ",
        ],
        role=[
            ("做了什么", "定义 q(xₜ|x₀) 闭式：任意 t 可一步采出带噪图"),
            ("有什么用", "训练时随机采 t 一次加噪造样本对；是后验与 ELBO 化简的地基"),
        ],
    ),
    dict(
        num="02", title="反向条件后验",
        formula="q(xₜ₋₁ | xₜ, x₀) = N(μ̃ₜ, β̃ₜ I)",
        dark="#2d5578", light="#edf3f8", line="#3c6f9c",
        math=[
            "贝叶斯公式与条件概率乘法链",
            "马尔可夫性：只保留相邻时间步",
            "高斯配方（配平方）：读出均值、方差",
            "精度相加，均值按精度加权",
        ],
        role=[
            ("做了什么", "用贝叶斯公式 + 高斯配方，求出真实反向一步的高斯分布"),
            ("有什么用", "作为 ELBO 每步 KL 的参照；均值改写成 ε 形式，网络只需预测噪声"),
        ],
    ),
    dict(
        num="03", title="ELBO 变分下界分解",
        formula="−log pθ(x₀) ≤ L_T + Σ Lₜ₋₁ + L₀",
        dark="#5b4a75", light="#f3f0f8", line="#75609a",
        math=[
            "变分推断 / Jensen 不等式：log pθ ≥ ELBO",
            "KL 非负性与链式分解",
            "马尔可夫链拆联合：q = ∏ q(xₜ|xₜ₋₁)",
            "前向 q 固定，反向 pθ 可学",
        ],
        role=[
            ("做了什么", "把算不动的 log pθ(x₀) 变成可优化下界，并按时间步拆成 T 项"),
            ("有什么用", "训练目标合法化；分清 L_T 常数、L₀ 小项、Lₜ₋₁ 主项"),
        ],
    ),
    dict(
        num="04", title="高斯 KL 化简 → 噪声预测",
        formula="Lₜ₋₁ = Cₜ + wₜ ‖ε − εθ(xₜ, t)‖²",
        dark="#7d5a1e", light="#faf4e6", line="#a5782c",
        math=[
            "两个高斯 KL 闭式：均值项 + 方差项",
            "配方代入：μ̃ₜ − μθ = 系数 × (ε − εθ)",
            "参数化：网络输出由 μθ 改为 εθ(xₜ, t)",
            "合并常数项，只剩逐元素平方误差",
        ],
        role=[
            ("做了什么", "用高斯 KL 闭式，把 Lₜ₋₁ 化成预测噪声的均方误差"),
            ("有什么用", "网络输出 εθ 与图像同形、不用学方差；loss 可反向传播"),
        ],
    ),
    dict(
        num="05", title="简化训练目标 L_simple",
        formula="L_simple = E‖ε − εθ(xₜ, t)‖²",
        dark="#3f6535", light="#eff6ec", line="#55824a",
        math=[
            "条件期望 = MSE 最优预测：E[ε|xₜ]",
            "重新加权：丢掉 wₜ 是设计选择",
            "蒙特卡洛估计：随机 t、x₀、ε 近似期望",
            "输出一行可执行的训练 loss",
        ],
        role=[
            ("做了什么", "丢掉权重 wₜ 得 L_simple，并说明最优解是条件期望 E[ε|xₜ]"),
            ("有什么用", "一行代码实现训练循环；εθ 等价于学 score，是采样与 DDIM 的起点"),
        ],
    ),
]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def char_w(ch: str, size: float) -> float:
    code = ord(ch)
    if 0x0300 <= code <= 0x036F:  # combining marks
        return 0.0
    if code >= 0x2E80:  # CJK + fullwidth punct
        return 1.0 * size
    if 0x2080 <= code <= 0x209C or 0x2070 <= code <= 0x207F:  # sub/superscripts
        return 0.48 * size
    if 0x0370 <= code <= 0x03FF:  # greek
        return 0.62 * size
    if ch in "ilI1.,:;|'!· ":
        return 0.32 * size
    if ch in "mwMW":
        return 0.85 * size
    if ch in "‖√≤≥−×→∏Σ":
        return 0.72 * size
    return 0.56 * size


def measure(s: str, size: float) -> float:
    return sum(char_w(c, size) for c in s)


def wrap(s: str, size: float, max_w: float):
    """按像素估算换行：标点不落行首；优先在标点/空格处断行。"""
    no_head = "，。；、：）】」》？！,.;:)"
    break_after = "，。；：、）】」》？！,.;:) "
    lines, cur, i, n = [], "", 0, len(s)

    def cw(t):
        return measure(t, size)

    while i < n:
        ch = s[i]
        if not cur or cw(cur + ch) <= max_w:
            cur += ch
            i += 1
            continue
        # 当前行放不下 ch
        if ch in no_head:  # 收尾标点：挂在行尾（允许极轻微溢出）
            cur += ch
            i += 1
            lines.append(cur)
            cur = ""
            continue
        # 在最近 12 个字符里找断点
        b = -1
        for k in range(len(cur) - 1, max(-1, len(cur) - 12), -1):
            if cur[k] in break_after:
                b = k + 1
                break
        if b > 0 and b >= max(1, int(len(cur) * 0.45)):
            lines.append(cur[:b].rstrip())
            cur = cur[b:].lstrip()
        else:
            lines.append(cur)
            cur = ""
    if cur:
        lines.append(cur)
    return lines


def T(x, y, s, size, fill=INK, weight=None, anchor=None, family=None,
      opacity=None, spacing=None):
    attrs = [f'x="{x}"', f'y="{y}"', f'font-size="{size}"', f'fill="{fill}"']
    attrs.append(f'font-family="{family or FONT}"')
    if weight:
        attrs.append(f'font-weight="{weight}"')
    if anchor:
        attrs.append(f'text-anchor="{anchor}"')
    if opacity is not None:
        attrs.append(f'opacity="{opacity}"')
    if spacing:
        attrs.append(f'letter-spacing="{spacing}"')
    return f'<text {" ".join(attrs)}>{esc(s)}</text>\n'


def rect(x, y, w, h, rx, fill, stroke=None, sw=1, opacity=None):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"'
    if stroke:
        s += f' stroke="{stroke}" stroke-width="{sw}"'
    if opacity is not None:
        s += f' opacity="{opacity}"'
    return s + "/>\n"


def bezier(x1, y1, x2, y2, color, sw=2.2, op=0.55):
    dx = x2 - x1
    return (f'<path d="M{x1},{y1} C{x1+dx*0.55},{y1} {x1+dx*0.45},{y2} {x2},{y2}" '
            f'fill="none" stroke="{color}" stroke-width="{sw}" opacity="{op}"/>\n')


def arrow_h(x1, x2, y, color, sw=2.0):
    head = f'<polygon points="{x2-8},{y-4.6} {x2},{y} {x2-8},{y+4.6}" fill="{color}" opacity="0.8"/>\n'
    line = f'<line x1="{x1}" y1="{y}" x2="{x2-6}" y2="{y}" stroke="{color}" stroke-width="{sw}" opacity="0.65"/>\n'
    return line + head


def build():
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n']
    s.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>\n')

    # ---------- 列标题 ----------
    headers = [
        (ROOT_X + 2, "总览 · DDPM 模型"),
        (STEP_X, "① 五步推导主线"),
        (MATH_X, "每一步用到的数学知识"),
        (ROLE_X, "这一步在 DDPM 中做了什么 · 有什么用"),
    ]
    for x, htext in headers:
        s.append(f'<rect x="{x}" y="42" width="5" height="24" rx="2.5" fill="#25564f"/>\n')
        s.append(T(x + 16, 62, htext, 23, fill="#163f39", weight="700", spacing="0.4"))
    s.append(f'<line x1="36" y1="80" x2="1884" y2="80" stroke="{RULE}" stroke-width="1.2"/>\n')

    # ---------- 根节点 ----------
    rx_, rw, rh = ROOT_X, ROOT_W, 252
    ry = CENTER_Y - rh / 2
    s.append(rect(rx_, ry, rw, rh, 18, "#17453f"))
    # 装饰
    s.append(f'<rect x="{rx_}" y="{ry}" width="{rw}" height="6" rx="3" fill="#c98a3a"/>\n')
    s.append(T(rx_ + 26, ry + 78, "DDPM 模型", 42, fill="#ffffff", weight="700", spacing="0.5"))
    s.append(T(rx_ + 27, ry + 112, "去噪扩散概率模型", 17.5, fill="#cfe3dd", spacing="1.2"))
    s.append(f'<line x1="{rx_+26}" y1="{ry+134}" x2="{rx_+rw-26}" y2="{ry+134}" stroke="#ffffff" stroke-width="1" opacity="0.35"/>\n')
    root_items = [
        "前向加噪 q：固定、无参数",
        "反向去噪 pθ：用网络学习",
        "训练目标：ELBO → 噪声 MSE",
    ]
    for i, it in enumerate(root_items):
        yy = ry + 170 + i * 32
        s.append(f'<circle cx="{rx_+34}" cy="{yy-6}" r="3.6" fill="#e6b25e"/>\n')
        s.append(T(rx_ + 48, yy, it, 16.5, fill="#eef6f3"))

    # ---------- 五步推导 ----------
    row_y = [ROWS_Y0 + i * (ROW_H + ROW_GAP) for i in range(5)]
    centers = [y + ROW_H / 2 for y in row_y]

    # 根到各步的连线（先画线，后画框）
    for cy, st in zip(centers, STEPS):
        s.append(bezier(rx_ + rw, CENTER_Y, STEP_X, cy, st["line"], sw=2.0, op=0.42))
    # 起点圆点
    s.append(f'<circle cx="{rx_+rw}" cy="{CENTER_Y}" r="4.5" fill="#17453f"/>\n')

    for i, (y, cy, st) in enumerate(zip(row_y, centers, STEPS)):
        color, dark, light = st["line"], st["dark"], st["light"]

        # 步骤框
        s.append(rect(STEP_X, y, STEP_W, ROW_H, 12, light, stroke=color, sw=1.1))
        s.append(f'<rect x="{STEP_X}" y="{y+14}" width="5.5" height="{ROW_H-28}" rx="2.7" fill="{color}"/>\n')
        # 编号圆
        bx, by = STEP_X + 42, y + 40
        s.append(f'<circle cx="{bx}" cy="{by}" r="18" fill="{color}"/>\n')
        s.append(T(bx, by + 6, st["num"], 17, fill="#ffffff", weight="700", anchor="middle", family="Microsoft YaHei"))
        # 标题
        s.append(T(STEP_X + 68, y + 50, st["title"], 24.5, fill=dark, weight="700", spacing="0.3"))
        # 公式
        s.append(T(STEP_X + 34, y + 116, st["formula"], 22, fill=dark, family=FONT_MATH))
        # 底部小注
        note = ["单步 → 多步闭式", "贝叶斯 → 高斯后验", "似然 → 下界分解", "分布距离 → 逐像素误差", "ELBO → 可训练目标"][i]
        s.append(T(STEP_X + 34, y + 152, note, 15, fill=MUTED, spacing="0.4"))

        # 步骤 → 数学
        s.append(arrow_h(STEP_X + STEP_W, MATH_X, cy, color))
        # 数学框
        s.append(rect(MATH_X, y, MATH_W, ROW_H, 12, "#fbfcfa", stroke="#d9e0dc", sw=1.0))
        lines_y = y + 42
        pad_x = MATH_X + 22
        max_w = MATH_W - 44
        for b in st["math"]:
            wrapped = wrap(b, 19, max_w - 16)
            for j, line in enumerate(wrapped):
                if j == 0:
                    s.append(f'<circle cx="{pad_x+4}" cy="{lines_y-6.5}" r="3.2" fill="{color}"/>\n')
                s.append(T(pad_x + 16, lines_y, line, 19, fill="#22302d"))
                lines_y += 27
            lines_y += 3

        # 数学 → 作用
        s.append(arrow_h(MATH_X + MATH_W, ROLE_X, cy, color))
        # 作用框
        s.append(rect(ROLE_X, y, ROLE_W, ROW_H, 12, "#ffffff", stroke="#d9e0dc", sw=1.0))
        ty = y + 34
        block_gap = 12
        max_w_role = ROLE_W - 44
        for bi, (label, text) in enumerate(st["role"]):
            full = f"{label}｜{text}"
            wrapped = wrap(full, 19, max_w_role)
            for j, line in enumerate(wrapped):
                if j == 0:
                    # 彩色标签 + 深色正文
                    prefix = f"{label}｜"
                    rest = line[len(prefix):] if line.startswith(prefix) else ""
                    s.append(
                        f'<text x="{ROLE_X+22}" y="{ty}" font-size="19" fill="{dark}" font-family="{FONT}" font-weight="700">'
                        f'{esc(prefix)}<tspan fill="#24302d" font-weight="400">{esc(rest)}</tspan></text>\n'
                    )
                else:
                    s.append(T(ROLE_X + 22, ty, line, 19, fill="#24302d"))
                ty += 27
            ty += block_gap

    # ---------- 页脚 ----------
    s.append(f'<line x1="36" y1="1042" x2="1884" y2="1042" stroke="{RULE}" stroke-width="1"/>\n')
    s.append(T(36, 1066, "DDPM 数学推导 · 汇报思维导图", 14.5, fill=MUTED, spacing="0.5"))
    s.append(T(1884, 1066, "推导主线：前向闭式 → 反向后验 → ELBO 分解 → KL 化简 → 噪声 MSE ｜ 来源：ddpm-math-selfstudy 讲义第 1–5 章",
               14.5, fill=MUTED, anchor="end", spacing="0.3"))

    s.append("</svg>\n")
    return "".join(s)


def main():
    svg = build()
    svg_path = HERE / "ddpm_math_mindmap.svg"
    svg_path.write_text(svg, encoding="utf-8")
    print("wrote", svg_path, len(svg), "chars")

    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    png_path = HERE / "ddpm_math_mindmap.png"
    uri = svg_path.resolve().as_uri()
    cmd = [edge, "--headless=new", "--disable-gpu", "--hide-scrollbars",
           "--force-device-scale-factor=2", f"--window-size={W},{H}",
           f"--screenshot={png_path}", uri]
    r = subprocess.run(cmd, capture_output=True, timeout=90)
    print("edge exit", r.returncode, "png exists", png_path.exists(),
          png_path.stat().st_size if png_path.exists() else 0)


if __name__ == "__main__":
    main()
