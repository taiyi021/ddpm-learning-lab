#!/usr/bin/env python3
"""Assemble report/report.md -> MathML HTML for Paged.js (DDPM learning report)."""
import html
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = Path(__file__).resolve().parent
BUILD = REPORT / ".build"
BUILD.mkdir(parents=True, exist_ok=True)
SRC = REPORT / "report.md"

ATTR_RE = re.compile(r"^(#{1,2})[ \t]+(.+?)[ \t]*\{#([A-Za-z0-9_-]+)([^}]*)\}[ \t]*$")


def clean_heading(text: str) -> str:
    text = re.sub(r"\$([^$]+)\$", lambda m: re.sub(r"[\\{}_^]", "", m.group(1)), text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = text.replace("**", "").replace("`", "")
    return text.strip()


def prepare(md: str):
    lines = md.splitlines()
    toc = []
    counter = 0
    in_code = False
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = ATTR_RE.match(line)
        if m:
            level = len(m.group(1))
            title = clean_heading(m.group(2))
            hid = m.group(3)
            toc.append((level, title, hid))
            continue
        m2 = re.match(r"^(#{1,2})[ \t]+(.+?)[ \t]*$", line)
        if m2:
            counter += 1
            level = len(m2.group(1))
            title = clean_heading(m2.group(2))
            hid = f"sec-{counter}"
            lines[i] = f"{m2.group(1)} {m2.group(2)} {{#{hid}}}"
            toc.append((level, title, hid))
    return "\n".join(lines) + "\n", toc


def build_toc(toc):
    items = []
    for level, title, hid in toc:
        cls = "toc-l1" if level == 1 else "toc-l2"
        items.append(f'<li class="{cls}"><a href="#{hid}">{html.escape(title)}</a></li>')
    return (
        '<section class="toc-page">\n'
        '<h1 class="toc-title">目录</h1>\n'
        '<nav aria-label="目录"><ul class="toc-list">\n'
        + "\n".join(items)
        + "\n</ul></nav>\n</section>\n"
    )


def main():
    md = SRC.read_text(encoding="utf-8")
    md, toc = prepare(md)
    combined = BUILD / "report.md"
    combined.write_text(md, encoding="utf-8")

    pandoc = shutil.which("pandoc")
    if not pandoc:
        for cand in [r"D:\Anaconda3\Library\bin\pandoc.exe", "/usr/bin/pandoc"]:
            if Path(cand).exists():
                pandoc = cand
                break
    if not pandoc:
        raise SystemExit("pandoc not found")

    body_html = BUILD / "body.html"
    subprocess.run(
        [pandoc, str(combined), "-f", "markdown", "-t", "html5",
         "--mathml", "--wrap=none", "-o", str(body_html)],
        check=True,
    )
    body = body_html.read_text(encoding="utf-8")

    # pandoc/texmath drops \tag in visual MathML; keep it as a right-aligned span.
    math_re = re.compile(r'<math display="block"[^>]*>.*?</math>', re.S)
    tag_re = re.compile(r'\\tag\{([^}]+)\}')

    def wrap_math(m):
        block = m.group(0)
        tm = tag_re.search(block)
        if tm:
            return f'<div class="eq-block">{block}<span class="eq-num">({html.escape(tm.group(1))})</span></div>'
        return f'<div class="eq-block">{block}</div>'

    body, n_eq = math_re.subn(wrap_math, body)
    toc_re = re.compile(r'<div id="toc-placeholder">\s*</div>')
    if not toc_re.search(body):
        raise SystemExit("TOC placeholder not found")
    body = toc_re.sub(build_toc(toc), body, count=1)

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DDPM 可复现学习实验报告：Baseline 与单变量 Ablation</title>
<link rel="stylesheet" href="/report/style.css">
<script src="/report/vendor/paged.polyfill.min.js"></script>
</head>
<body>
{body}
</body>
</html>
"""
    out = BUILD / "report.html"
    out.write_text(doc, encoding="utf-8")
    print(f"equation blocks: {n_eq}")
    print(f"wrote {out} ({len(doc):,} chars, {len(toc)} TOC entries)")


if __name__ == "__main__":
    main()
