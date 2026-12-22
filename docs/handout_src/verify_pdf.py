#!/usr/bin/env python3
"""校验 docs/DDPM实验与讲义.pdf 并导出逐页预览图（人工检查排版用）。

用法（仓库根目录）：
    python docs/handout_src/verify_pdf.py
输出：
    docs/handout_src/.build/pages/page-XX.png     每页一张（约 100 dpi）
    docs/handout_src/.build/pages/sheet-X.png     每 4 页拼一张 contact sheet
"""

from __future__ import annotations

import sys
from pathlib import Path

import fitz  # PyMuPDF

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent.parent
PDF = REPO_ROOT / "docs" / "DDPM_实验与消融讲义.pdf"
OUT = SRC_DIR / ".build" / "pages"

REQUIRED = [
    "学习地图", "PyCharm", "专业版", "社区版", "jupyter notebook", "提示词",
    "前向加噪", "重参数化", "时间步嵌入", "训练循环", "反向生成", "跳步",
    "消融", "时间步条件", "噪声调度", "预测目标", "最后一步", "默写",
    "常见错误", "自测", "学习时间",
]


def main() -> int:
    if not PDF.exists():
        print("PDF not found:", PDF)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()

    doc = fitz.open(PDF)
    issues: list[str] = []
    print(f"file   : {PDF}")
    print(f"size   : {PDF.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"pages  : {doc.page_count}")
    print(f"meta   : {doc.metadata}")
    toc = doc.get_toc()
    print(f"outline: {len(toc)} entries; first: {toc[:3]}")

    texts = []
    for i, page in enumerate(doc):
        w, h = page.rect.width, page.rect.height
        if abs(w - 595.28) > 1.5 or abs(h - 841.89) > 1.5:
            issues.append(f"page {i + 1} not A4: {w:.1f} x {h:.1f} pt")
        t = page.get_text()
        texts.append(t)
        pix = page.get_pixmap(dpi=100)
        pix.save(OUT / f"page-{i + 1:02d}.png")

    all_text = "\n".join(texts)
    for key in REQUIRED:
        if key not in all_text:
            issues.append(f"missing text: {key}")
    bad = all_text.count("\ufffd")
    if bad:
        issues.append(f"U+FFFD replacement chars: {bad}")

    blank = [i + 1 for i, t in enumerate(texts) if len(t.strip()) < 30]
    if blank:
        issues.append(f"blank-ish pages: {blank}")

    # 文本块 / 图片越界检测（页面 bounds 与 19mm 内容区）
    margin = 19 * 72 / 25.4
    overflow_pages = []
    for i, page in enumerate(doc):
        w, h = page.rect.width, page.rect.height
        for b in page.get_text("blocks"):
            x0, y0, x1, y1 = b[:4]
            if x1 > w + 1 or y1 > h + 1 or x0 < -1 or y0 < -1:
                overflow_pages.append((i + 1, "text", round(x1, 1)))
            elif i > 0 and (x1 > w - margin + 7 or x0 < margin - 7):
                # 允许页眉页脚（位于上下边距区）；容差 7pt 吸收字形包围盒与取整误差
                if y0 > 40 and y1 < h - 40:
                    overflow_pages.append((i + 1, "text-content", round(x0, 1), round(x1, 1)))
        if i == 0:
            continue  # 封面为出血版式，不套用正文边距
        for info in page.get_image_info():
            x0, y0, x1, y1 = info["bbox"]
            if x1 > w - margin + 7 or x0 < margin - 7:
                overflow_pages.append((i + 1, "image", round(x0, 1), round(x1, 1)))
    if overflow_pages:
        issues.append(f"overflow blocks (first 10): {overflow_pages[:10]}")

    # 每页信息摘要
    for i, page in enumerate(doc):
        imgs = len(page.get_image_info())
        drawings = len(page.get_drawings())
        first_line = next((ln.strip() for ln in texts[i].splitlines() if ln.strip()), "")
        print(f"  p{i + 1:02d}: chars={len(texts[i].strip()):4d} images={imgs} drawings={drawings:3d} | {first_line[:38]}")

    # contact sheets: 4 pages per image (2x2)
    per_sheet = 4
    cols, rows = 2, 2
    for s in range(0, doc.page_count, per_sheet):
        pages = list(range(s, min(s + per_sheet, doc.page_count)))
        scale = 0.52
        pw = int(595 * scale)
        ph = int(842 * scale)
        gap = 14
        sheet = fitz.open()
        sheet_page = sheet.new_page(width=cols * pw + (cols + 1) * gap, height=rows * ph + (rows + 1) * gap)
        for k, pno in enumerate(pages):
            r, c = divmod(k, cols)
            x = gap + c * (pw + gap)
            y = gap + r * (ph + gap)
            sheet_page.show_pdf_page(fitz.Rect(x, y, x + pw, y + ph), doc, pno)
        sheet_page.get_pixmap(dpi=110).save(OUT / f"sheet-{s // per_sheet + 1}.png")
        sheet.close()

    print("\n== RESULT ==")
    if issues:
        for it in issues:
            print("  ISSUE:", it)
        return 2
    print("  all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
