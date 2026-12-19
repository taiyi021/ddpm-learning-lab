#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DDPM 数学推导 XMind 风格思维导图（16:9）。
中心主题 → 5 个主分支（右 ①③⑤ / 左 ②④）→ 每条分支 3 个关键词叶子：数学 / 公式 / 作用。
纯标准库生成 SVG，再用 Edge headless 渲染 PNG。
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 1920, 1080

FONT = "Microsoft YaHei, Noto Sans SC, sans-serif"
FONT_MATH = "Cambria Math, Microsoft YaHei, serif"
MUTED = "#7b8c88"

CX, CY = 960, 540

BRANCHES = [
    dict(num="①", title="前向过程闭式化", side="R", y=206,
         color="#2f7d73", dark="#1f5f58", light="#e9f4f1",
         leaves=[
             ("数学", "重参数化 · 独立高斯相加 · 归纳法"),
             ("公式", "xₜ = √ᾱₜ x₀ + √(1 − ᾱₜ) ε"),
             ("作用", "任意 t 一步加噪；训练随机采 t"),
         ]),
    dict(num="②", title="反向条件后验", side="L", y=330,
         color="#3d76a3", dark="#29557a", light="#ebf2f9",
         leaves=[
             ("数学", "贝叶斯公式 · 高斯配方 · 精度加权"),
             ("公式", "q(xₜ₋₁|xₜ,x₀) = N(μ̃ₜ, β̃ₜ I)"),
             ("作用", "真实反向一步的参照；网络只预测噪声"),
         ]),
    dict(num="③", title="ELBO 变分下界分解", side="R", y=540,
         color="#7a65a0", dark="#564474", light="#f1eef8",
         leaves=[
             ("数学", "Jensen 不等式 · KL 链式 · 马尔可夫链"),
             ("公式", "−log pθ(x₀) ≤ L_T + ΣLₜ₋₁ + L₀"),
             ("作用", "log pθ(x₀) 变可优化下界；拆出 T 项"),
         ]),
    dict(num="④", title="KL 化简 → 噪声预测", side="L", y=750,
         color="#aa7c30", dark="#7c5a1f", light="#faf3e4",
         leaves=[
             ("数学", "高斯 KL 闭式 · 配方代入 · 参数化 εθ"),
             ("公式", "Lₜ₋₁ = Cₜ + wₜ‖ε − εθ(xₜ,t)‖²"),
             ("作用", "分布距离 → 噪声 MSE；不学方差、可反传"),
         ]),
    dict(num="⑤", title="简化训练目标 L_simple", side="R", y=874,
         color="#5a8a4c", dark="#3e6535", light="#eef6ea",
         leaves=[
             ("数学", "条件期望 = MSE 最优 · 重加权 · 蒙特卡洛"),
             ("公式", "L_simple = E‖ε − εθ(xₜ,t)‖²"),
             ("作用", "一行 loss 可训练；εθ 等价 score"),
         ]),
]

MAIN_W, MAIN_H = 300, 66
LEAF_H = 40


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def char_w(ch: str, size: float) -> float:
    code = ord(ch)
    if 0x0300 <= code <= 0x036F:
        return 0.0
    if code >= 0x2E80:
        return 1.0 * size
    if 0x2080 <= code <= 0x209C or 0x2070 <= code <= 0x207F:
        return 0.48 * size
    if 0x0370 <= code <= 0x03FF:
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


def T(x, y, s, size, fill, weight=None, anchor=None, family=None,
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
    s = f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"'
    if stroke:
        s += f' stroke="{stroke}" stroke-width="{sw}"'
    if opacity is not None:
        s += f' opacity="{opacity}"'
    return s + "/>\n"


def curve(x1, y1, x2, y2, color, sw, op):
    # 水平方向平滑三次贝塞尔，端点切线水平
    dx = x2 - x1
    return (f'<path d="M{x1:.1f},{y1:.1f} C{x1+dx*0.52:.1f},{y1:.1f} '
            f'{x1+dx*0.48:.1f},{y2:.1f} {x2:.1f},{y2:.1f}" fill="none" '
            f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round" opacity="{op}"/>\n')


def build():
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n']
    s.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>\n')
    # 中心柔光底
    s.append('<circle cx="960" cy="540" r="330" fill="#eef6f3" opacity="0.55"/>\n')

    # ---------- 先画连线 ----------
    # 右主分支叶子位置：leaf_x = 1502, w = 388, 高度 40，竖向偏移 -52/0/+52
    # 左主分支叶子位置：leaf_x = 28, w = 402
    leaf_geo = {}
    for br in BRANCHES:
        my = br["y"]
        if br["side"] == "R":
            mx = 1172
            lx, lw = 1504, 386
            # 中心 → 主节点
            s.append(curve(1120, CY, mx, my, br["color"], 7.0, 0.82))
            # 主节点 → 各叶子
            for i, _ in enumerate(br["leaves"]):
                ly = my + (i - 1) * 52
                s.append(curve(mx + MAIN_W, my, lx, ly, br["color"], 3.2, 0.50))
                leaf_geo[(br["num"], i)] = (lx, ly, lw, "R")
        else:
            mx = 452
            lx, lw = 20, 398
            s.append(curve(800, CY, mx + MAIN_W, my, br["color"], 7.0, 0.82))
            for i, _ in enumerate(br["leaves"]):
                ly = my + (i - 1) * 52
                s.append(curve(mx, my, lx + lw, ly, br["color"], 3.2, 0.50))
                leaf_geo[(br["num"], i)] = (lx, ly, lw, "L")

    # ---------- 中心主题 ----------
    cw, ch = 320, 132
    s.append(rect(CX - cw / 2 + 0, CY - ch / 2 + 4, cw, ch, 30, "#0f2f2b", opacity=0.10))
    s.append(rect(CX - cw / 2, CY - ch / 2, cw, ch, 30, "#17453f"))
    s.append(rect(CX - cw / 2 + 26, CY - ch / 2 + 18, 40, 4, 2, "#e0a94f"))
    s.append(T(CX, CY - 12, "DDPM 数学推导", 32, "#ffffff", weight="700", anchor="middle", spacing="0.6"))
    s.append(T(CX, CY + 24, "五步：ELBO → 噪声 MSE", 16.5, "#cfe3dd", anchor="middle", spacing="0.6"))

    # ---------- 主分支与叶子 ----------
    for br in BRANCHES:
        side, my = br["side"], br["y"]
        mx = 1172 if side == "R" else 452
        # 主节点阴影 + 实色药丸
        s.append(rect(mx, my - MAIN_H / 2 + 3, MAIN_W, MAIN_H, 33, "#0f2f2b", opacity=0.10))
        s.append(rect(mx, my - MAIN_H / 2, MAIN_W, MAIN_H, 33, br["color"]))
        title = f"{br['num']} {br['title']}"
        fs = 21.5
        while measure(title, fs) * 1.08 > MAIN_W - 28 and fs > 17.5:
            fs -= 0.5
        s.append(T(mx + MAIN_W / 2, my + fs * 0.36, title, fs, "#ffffff",
                   weight="700", anchor="middle", spacing="0.3"))

        for i, (tag, body) in enumerate(br["leaves"]):
            lx, ly, lw, _ = leaf_geo[(br["num"], i)]
            top = ly - LEAF_H / 2
            s.append(rect(lx, top, lw, LEAF_H, 20, br["light"], stroke=br["color"], sw=1.1))
            # 小标签
            tag_w = measure(tag, 15.5) * 1.05 + 2
            s.append(T(lx + 16, ly + 5.4, tag, 15.5, br["dark"], weight="700"))
            # 正文（自动缩放/校验）
            body_x = lx + 16 + tag_w + 9
            avail = lx + lw - 14 - body_x
            fam = FONT_MATH if tag == "公式" else FONT
            fsz = 18.2
            while measure(body, fsz) > avail and fsz > 14.5:
                fsz -= 0.3
            if measure(body, fsz) > avail + 1:
                print(f"WARN overflow {br['num']} {tag}: need {measure(body, fsz):.0f} > {avail:.0f} fs={fsz:.1f}")
            s.append(T(body_x, ly + 6.4, body, round(fsz, 1), "#20302d", family=fam))
        print(f"branch {br['num']} ok")

    # ---------- 页脚 ----------
    s.append(T(36, 1058, "DDPM 数学推导 · 汇报思维导图（XMind 风格）", 14, MUTED, spacing="0.4"))
    s.append(T(1884, 1058, "来源：ddpm-math-selfstudy 讲义第 1–5 章 ｜ 实验报告 ddpm_learning_report.pdf",
               14, MUTED, anchor="end", spacing="0.3"))

    s.append("</svg>\n")
    return "".join(s)


def main():
    svg = build()
    svg_path = HERE / "ddpm_math_xmind.svg"
    svg_path.write_text(svg, encoding="utf-8")
    print("wrote", svg_path, len(svg), "chars")

    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    png_path = HERE / "ddpm_math_xmind.png"
    cmd = [edge, "--headless=new", "--disable-gpu", "--hide-scrollbars",
           "--force-device-scale-factor=2", f"--window-size={W},{H}",
           f"--screenshot={png_path}", svg_path.resolve().as_uri()]
    r = subprocess.run(cmd, capture_output=True, timeout=90)
    print("edge exit", r.returncode, "png exists", png_path.exists(),
          png_path.stat().st_size if png_path.exists() else 0)


if __name__ == "__main__":
    main()
