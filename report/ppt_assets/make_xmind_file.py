#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成真正的 XMind（xmind-zen）文件：DDPM 数学推导（精简为公式/知识名称级）。
content.json: 中心主题 -> 5 步推导分支 -> 每支 3 个叶子（公式 / 数学 / 作用）。
"""
import json
import uuid
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "ddpm_math_xmind.xmind"

TREE = {
    "title": "DDPM 数学推导",
    "children": [
        {
            "title": "① 前向过程闭式化",
            "children": [
                {"title": "公式：前向闭式 q(xₜ|x₀)"},
                {"title": "数学：重参数化、独立高斯相加、数学归纳法"},
                {"title": "作用：任意 t 一步加噪"},
            ],
        },
        {
            "title": "② 反向条件后验",
            "children": [
                {"title": "公式：后验 q(xₜ₋₁|xₜ,x₀)"},
                {"title": "数学：贝叶斯公式、高斯配方、精度加权"},
                {"title": "作用：真实反向一步的参照"},
            ],
        },
        {
            "title": "③ ELBO 变分下界分解",
            "children": [
                {"title": "公式：ELBO 分解 L_T + ΣLₜ₋₁ + L₀"},
                {"title": "数学：Jensen 不等式、KL 散度、马尔可夫链"},
                {"title": "作用：可优化下界，拆出 T 个时间步"},
            ],
        },
        {
            "title": "④ KL 化简 → 噪声预测",
            "children": [
                {"title": "公式：噪声 MSE Lₜ₋₁ ∝ ‖ε − εθ‖²"},
                {"title": "数学：高斯 KL 闭式、配方法、参数化"},
                {"title": "作用：分布距离 → 预测噪声"},
            ],
        },
        {
            "title": "⑤ 简化训练目标",
            "children": [
                {"title": "公式：L_simple 简化损失"},
                {"title": "数学：条件期望、重新加权、蒙特卡洛"},
                {"title": "作用：可训练目标（等价 score）"},
            ],
        },
    ],
}


def uid():
    return uuid.uuid4().hex


def topic(node):
    t = {"id": uid(), "class": "topic", "title": node["title"]}
    kids = node.get("children")
    if kids:
        t["children"] = {"attached": [topic(k) for k in kids]}
    return t


def main():
    content = [
        {
            "id": uid(),
            "class": "sheet",
            "title": "DDPM 数学推导",
            "rootTopic": topic(TREE),
        }
    ]
    manifest = {"file-entries": {"content.json": {}, "metadata.json": {}}}
    metadata = {"creator": {"name": "WorkBuddy", "version": "1.0"}}
    readme = ""  # 不需要

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        # manifest.json 必须是第一个条目
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
        z.writestr("metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2))
        z.writestr("content.json", json.dumps(content, ensure_ascii=False, indent=2))

    # 自检：条目顺序 / JSON 可读 / 节点计数
    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
        loaded = json.loads(z.read("content.json").decode("utf-8"))
        json.loads(z.read("manifest.json").decode("utf-8"))
        json.loads(z.read("metadata.json").decode("utf-8"))
    total = 0

    def count(t):
        nonlocal total
        total += 1
        for k in t.get("children", {}).get("attached", []):
            count(k)

    count(loaded[0]["rootTopic"])
    print("wrote", OUT, OUT.stat().st_size, "bytes")
    print("entries:", names, "| topics:", total)


if __name__ == "__main__":
    main()
