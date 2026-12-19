#!/usr/bin/env python3
"""Validate report/ddpm_learning_report.pdf and export sample pages."""
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
PDF = REPORT / "ddpm_learning_report.pdf"
OUT = REPORT / ".build" / "samples"
OUT.mkdir(parents=True, exist_ok=True)

try:
    import fitz  # PyMuPDF
except Exception as e:
    print("PyMuPDF not available, skip PDF verification:", e)
    sys.exit(0)

doc = fitz.open(PDF)
print("file:", PDF, "size:", PDF.stat().st_size, "bytes")
print("pages:", doc.page_count)
print("metadata.title:", (doc.metadata or {}).get("title"))
toc = doc.get_toc()
print("bookmarks:", len(toc))
for item in toc[:8]:
    print("  toc:", item)

issues = []
if doc.page_count < 16:
    issues.append(f"page count suspiciously small: {doc.page_count}")
for i in range(min(3, doc.page_count)):
    r = doc[i].rect
    print(f"page {i+1} size: {r.width:.1f} x {r.height:.1f} pt")
    if abs(r.width - 595.3) > 3 or abs(r.height - 841.9) > 3:
        issues.append(f"page {i+1} not A4: {r.width:.1f}x{r.height:.1f}")

texts = [p.get_text() for p in doc]
required = [
    "学习地图", "DDPM 数学回顾", "实验方法", "Baseline", "Ablation A",
    "Ablation B", "Ablation C", "Ablation D", "失败实验", "Checklist",
    "理解检查", "复现命令", "附录 A", "附录 B", "附录 C",
]
for key in required:
    found = any(key in t for t in texts)
    print(f"contains {key!r}:", found)
    if not found:
        issues.append(f"missing text: {key}")

bad_chars = sum(t.count("\ufffd") for t in texts)
print("replacement chars:", bad_chars)
if bad_chars:
    issues.append(f"found {bad_chars} U+FFFD replacement chars")

blank = [i + 1 for i, t in enumerate(texts) if len(t.strip()) < 10]
print("blank-ish pages:", blank)
if blank:
    issues.append(f"blank pages: {blank}")

overflow_pages = []
for i, page in enumerate(doc):
    w, h = page.rect.width, page.rect.height
    for b in page.get_text("blocks"):
        x0, y0, x1, y1 = b[:4]
        if x1 < 0 or y1 < 0 or x0 > w or y0 > h:
            overflow_pages.append(i + 1)
            break
print("pages with blocks outside page:", sorted(set(overflow_pages)))
if overflow_pages:
    issues.append(f"text blocks outside page: {sorted(set(overflow_pages))}")

links_total = sum(len(p.get_links()) for p in doc)
print("total links:", links_total)
if links_total < 20:
    issues.append(f"too few links: {links_total}")
if len(toc) < 20:
    issues.append(f"too few bookmarks: {len(toc)}")

# render selected sample pages for visual inspection
targets = ["学习地图", "DDPM 数学回顾", "实验方法", "Baseline", "Ablation A",
           "Ablation B", "Ablation C", "Ablation D", "理解检查", "复现命令"]
sel = [0, 1]
for name in targets:
    for i, t in enumerate(texts):
        if name in t and i not in sel and i > 1:
            sel.append(i)
            break
sel = sel[:12]
for i in sel:
    if i < doc.page_count:
        out = OUT / f"page-{i+1:02d}.png"
        doc[i].get_pixmap(dpi=110).save(out)
        print("sample:", out.name)
print("issues:", issues if issues else "none")
doc.close()
