#!/usr/bin/env python3
"""把 handout.md 组装为 .build/handout.html（Paged.js 分页 + MathML 公式 + 代码高亮）。

用法（由 docs/handout_src 目录或仓库根目录执行均可）：
    python docs/handout_src/build.py

流程：
1. 扫描 Markdown 的 h1 / h2 标题，生成目录（TOC）条目；
2. 把每个独立公式 $$ ... $$ 单独交给 Pandoc 转成 MathML，带 \\tag{2.1} 的公式包成
   “浅色底框 + 右侧编号”的 eq-block；这样公式编号不依赖 MathML 对 \\tag 的支持；
3. 整篇 Markdown 交给 Pandoc（--mathml --highlight-style=tango）转 HTML；
4. 拼上封面、目录页，写出 .build/handout.html。
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent.parent
BUILD = SRC_DIR / ".build"
SRC = SRC_DIR / "handout.md"

DOC_TITLE = "DDPM 实验与消融讲义"
REPO_URL = "github.com/taiyi021/ddpm-learning-lab"
BRANCH = "feat/ddpm-ablation-pycharm-course"

CODE_FENCE_RE = re.compile(r"(^```[^\n]*\n.*?^```[ \t]*$)", re.S | re.M)
EQ_RE = re.compile(r"\$\$(.+?)\$\$", re.S)
TAG_RE = re.compile(r"\\tag\{([^{}]+)\}")
HEADING_RE = re.compile(r"^(#{1,2})[ \t]+(.+?)[ \t]*\{#([A-Za-z0-9_.-]+)\}[ \t]*$")
TOKEN_RE = re.compile(r"EQBLOCKTOKEN(\d+)END")


def find_pandoc() -> str:
    for cand in (
        shutil.which("pandoc"),
        r"D:\Anaconda3\Library\bin\pandoc.exe",
        r"C:\Program Files\Pandoc\pandoc.exe",
    ):
        if cand and Path(cand).exists():
            return cand
    raise SystemExit("pandoc not found; install pandoc 3.x first")


def clean_heading_text(text: str) -> str:
    """去掉标题中的 markdown 标记，便于放进目录。"""
    text = re.sub(r"\$([^$]+)\$", lambda m: re.sub(r"[\\{}_^]", "", m.group(1)), text)
    text = text.replace("**", "").replace("`", "")
    return text.strip()


def collect_toc(md: str) -> List[Tuple[int, str, str]]:
    """返回 [(level, title, id), ...]，忽略代码块内的 # 行。"""
    toc: List[Tuple[int, str, str]] = []
    in_code = False
    for line in md.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = HEADING_RE.match(line)
        if m:
            hid = m.group(3)
            # 附录的小节不再进目录（PDF 书签仍保留），避免目录多出 1 页零散条目
            if hid in {"sa1", "sa2", "sb1", "sb2", "sb3", "sb4"}:
                continue
            toc.append((len(m.group(1)), clean_heading_text(m.group(2)), hid))
    return toc


def latex_to_mathml(latex: str, pandoc: str) -> str:
    """调用 Pandoc 把单个 LaTeX 公式转成 MathML 片段。"""
    proc = subprocess.run(
        [pandoc, "-f", "markdown", "-t", "html5", "--mathml", "--wrap=none"],
        input=f"$${latex}$$\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    m = re.search(r"<math\b.*?</math>", proc.stdout, flags=re.S)
    if not m:
        raise RuntimeError(f"Pandoc 未能把公式转换为 MathML：{latex[:80]}")
    return m.group(0)


def convert_equations(md: str, pandoc: str) -> Tuple[str, List[Tuple[str, Optional[str]]]]:
    """把非代码区域的每个 $$...$$ 换成占位符 + MathML 块。"""
    blocks: List[Tuple[str, Optional[str]]] = []
    segments = CODE_FENCE_RE.split(md)
    out: List[str] = []
    for seg in segments:
        if seg.startswith("```"):
            out.append(seg)
            continue

        def repl(match: re.Match) -> str:
            latex = match.group(1).strip()
            number: Optional[str] = None
            tag_match = TAG_RE.search(latex)
            if tag_match:
                number = tag_match.group(1)
                latex = TAG_RE.sub("", latex).strip()
            mathml = latex_to_mathml(latex, pandoc)
            idx = len(blocks)
            blocks.append((mathml, number))
            return f"\n\nEQBLOCKTOKEN{idx}END\n\n"

        out.append(EQ_RE.sub(repl, seg))
    return "".join(out), blocks


def render_eq_block(mathml: str, number: Optional[str]) -> str:
    num_html = f'<span class="eq-num">({html.escape(number)})</span>' if number else ""
    return f'<div class="eq-block"><div class="eq-body">{mathml}</div>{num_html}</div>'


def build_toc_html(toc: List[Tuple[int, str, str]]) -> str:
    items = []
    for level, title, hid in toc:
        cls = "toc-l1" if level == 1 else "toc-l2"
        items.append(f'<li class="{cls}"><a href="#{hid}"><span class="toc-text">{html.escape(title)}</span></a></li>')
    return (
        '<section class="toc-page">\n'
        '<div class="toc-kicker">CONTENTS · 目录</div>\n'
        '<div class="toc-title">目 录</div>\n'
        '<ul class="toc-list">\n' + "\n".join(items) + "\n</ul>\n"
        "</section>\n"
    )


COVER_HTML = f"""
<section class="cover">
  <div class="cover-band"></div>
  <div class="cover-top">
    <span class="cover-tag">深度学习 · 生成模型实验课程</span>
    <span class="cover-tag-en">DENOISING DIFFUSION PROBABILISTIC MODELS</span>
  </div>
  <div class="cover-main">
    <div class="cover-kicker">PyCharm · Notebook · AI 协作：从零跑通基础实验与消融实验</div>
    <div class="cover-title">DDPM 实验与<br/>消融讲义</div>
    <div class="cover-sub">前向加噪 · 噪声预测 · 反向生成：手把手跑通、读懂、默写并做 5 组消融</div>
    <div class="cover-rule"></div>
    <p class="cover-desc">用一个轻量 MNIST DDPM 项目，把“跑通 → 读懂 → 自己敲 → 做消融 → 用 AI 协作”串成一条学习路径：手把手配置 PyCharm 与 Jupyter，逐行对照前向加噪、噪声预测、训练与采样公式，用 5 组消融实验量出每个模块的影响，并教你把外围工程交给 AI、把核心算法牢牢握在自己手里。</p>
    <div class="cover-pills">
      <span>PyCharm 零基础</span><span>Notebook 教学</span><span>AI 协作工作流</span><span>5 组消融实验</span><span>核心代码默写</span>
    </div>
  </div>
  <div class="cover-meta">
    <div><b>代码仓库</b>{REPO_URL}</div>
    <div><b>分支</b>{BRANCH}</div>
    <div><b>实验环境</b>PyTorch 2.8.0 + CUDA 12.8 · NVIDIA RTX 3060 Laptop GPU</div>
    <div><b>数据集</b>MNIST（28×28 灰度，60,000 张训练图）</div>
    <div><b>日期</b>2026 年 12 月 22 日</div>
  </div>
  <div class="cover-foot">配套材料：<code>src/</code> · <code>outputs/baseline|ablation/</code> · 两个 Notebook · <code>practice_core.py</code> · 讲义源码 <code>docs/handout_src/</code></div>
</section>
"""


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    pandoc = find_pandoc()
    md = SRC.read_text(encoding="utf-8")

    toc = collect_toc(md)
    if not toc:
        raise SystemExit("没有在 handout.md 中找到带 {#id} 的 h1/h2 标题")

    md_with_tokens, blocks = convert_equations(md, pandoc)

    combined = BUILD / "handout_tokens.md"
    combined.write_text(md_with_tokens, encoding="utf-8")

    body_path = BUILD / "body.html"
    subprocess.run(
        [
            pandoc,
            str(combined),
            "-f",
            "markdown+implicit_figures+fenced_divs+bracketed_spans+tex_math_dollars",
            "-t",
            "html5",
            "--mathml",
            "--highlight-style=tango",
            "--wrap=none",
            "-o",
            str(body_path),
        ],
        check=True,
    )
    body = body_path.read_text(encoding="utf-8")

    # 用 MathML 块替换占位符（Pandoc 通常把独立占位符包在 <p> 里）
    for idx, (mathml, number) in enumerate(blocks):
        block_html = render_eq_block(mathml, number)
        token = f"EQBLOCKTOKEN{idx}END"
        body, n = re.subn(rf"<p>\s*{token}\s*</p>", lambda _m, b=block_html: b, body)
        if n == 0:
            body = body.replace(token, block_html)

    leftover = TOKEN_RE.findall(body)
    if leftover:
        raise SystemExit(f"仍有未替换的公式占位符：{leftover[:5]}")

    # 把“代码标签 + 代码块”包成不可分页的 code-card（Paged.js 对嵌套块的分页保护更稳）
    labeled = re.compile(
        r'(<div class="code-label">\s*.*?\s*</div>\s*<div class="sourceCode"[^>]*>.*?</pre></div>)',
        re.S,
    )
    body, n_labeled = labeled.subn(lambda m: f'<div class="code-card">{m.group(1)}</div>', body)

    def wrap_plain(m: re.Match) -> str:
        # 已经被包进 code-card 的不再重复包裹
        start = m.start()
        prefix = body[max(0, start - 40):start]
        if '<div class="code-card">' in prefix[-25:]:
            return m.group(0)
        return f'<div class="code-card plain">{m.group(0)}</div>'

    # 逐个处理未带标签的 sourceCode（如目录树、bash 命令）
    out_parts = []
    pos = 0
    for m in re.finditer(r'<div class="sourceCode"[^>]*>.*?</pre></div>', body, flags=re.S):
        out_parts.append(body[pos:m.start()])
        before = body[max(0, m.start() - 60):m.start()]
        if '<div class="code-label">' in before and before.rstrip().endswith('</div>') and '<div class="code-card">' in before:
            out_parts.append(m.group(0))
        else:
            out_parts.append(f'<div class="code-card plain">{m.group(0)}</div>')
        pos = m.end()
    out_parts.append(body[pos:])
    body = "".join(out_parts)
    print(f"code cards: labeled={n_labeled}")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{DOC_TITLE}</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="/docs/handout_src/style.css">
<script src="/docs/handout_src/vendor/paged.polyfill.min.js"></script>
</head>
<body>
{COVER_HTML}
{build_toc_html(toc)}
<main class="content">
{body}
</main>
</body>
</html>
"""
    out = BUILD / "handout.html"
    out.write_text(doc, encoding="utf-8")
    print(f"equations: {len(blocks)} (numbered: {sum(1 for _, n in blocks if n)})")
    print(f"toc entries: {len(toc)}")
    print(f"wrote {out} ({len(doc):,} chars)")


if __name__ == "__main__":
    main()
