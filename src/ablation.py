"""DDPM 消融实验统一入口（PyCharm 可直接右键 Run，或命令行运行）。

用法：
    python -m src.ablation                      # 跑全部 5 组消融 + 汇总表/图（已完成的训练会跳过）
    python src/ablation.py                      # 同上（PyCharm 右键 Run）
    python -m src.ablation --only time_embedding,reverse_noise
    python -m src.ablation --only cosine_schedule --force
    python -m src.ablation --report-only        # 只重新汇总表与对比图
    python -m src.ablation --list

5 组消融（每次只改一个因素；固定 seed=42、batch=128、训练 8 epoch = 3744 步）：
    ① time_embedding     有/无时间步嵌入（重新训练）
    ② beta_schedule      linear β vs cosine β（重新训练）
    ③ reverse_noise      stochastic（基线）vs deterministic vs noisy_last（采样阶段，沿用基线权重）
    ④ sampling_steps     1000 vs 200 vs 50 步均匀跳步（采样阶段，沿用基线权重）
    ⑤ prediction_target  epsilon vs x0（重新训练）

输出（outputs/ablation/）：
    baseline_8ep/ no_time_embedding/ cosine_schedule/ predict_x0/
    sampling_deterministic/ sampling_noisy_last/ sampling_steps_200/ sampling_steps_50/
        ├── samples.png（64 张，8×8，seed=123）、samples.npy
        ├── sample_metrics.json
        └── （训练型实验还有）checkpoint.pt、loss.csv、loss_curve.png、train_metrics.json
    comparison_table.csv / comparison_table.md   统一对比表
    loss_curves_overlay.png                      多条 loss 曲线叠加
    samples_*.png                                5 组同种子并排样本图
    metrics_overview.png                         指标总览柱状图
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_ablation_specs, get_experiment_config
from src.sample import generate_samples, load_model_for_sampling
from src.train import train_experiment
from src.utils import PROJECT_ROOT, ensure_dir, resolve_device, resolve_path, save_json, set_seed
from src.visualize import (
    plot_comparison_strip,
    plot_loss_curves_overlay,
    plot_metrics_overview,
)

ABLATION_DIR = resolve_path("outputs/ablation")

GROUP_COLORS = {
    "baseline": "#1f6f66",
    "time_embedding": "#c07a3e",
    "beta_schedule": "#3d6fa3",
    "reverse_noise": "#8a5aa8",
    "sampling_steps": "#4f8a5b",
    "prediction_target": "#b05a6a",
}

# 短标签（用于并排图与柱状图；长解释在 config 的 label 字段里）
SHORT = {
    "baseline_8ep": "基线（8ep）",
    "no_time_embedding": "无时间嵌入",
    "cosine_schedule": "余弦 β",
    "predict_x0": "预测 x0",
    "sampling_deterministic": "确定性反向",
    "sampling_noisy_last": "末步加噪*",
    "sampling_steps_200": "跳步 200",
    "sampling_steps_50": "跳步 50",
}

# 每组消融的并排图配置：(group, 文件名, 图标题)
GROUP_FIGURES = [
    ("time_embedding", "samples_time_embedding.png", "消融① 时间步条件：去掉 time embedding（同一批初始噪声，各 8 个样本）"),
    ("beta_schedule", "samples_beta_schedule.png", "消融② 噪声调度：线性 β vs 余弦 β（同一批初始噪声，各 8 个样本）"),
    ("reverse_noise", "samples_reverse_noise.png", "消融③ 反向采样噪声：随机 / 确定性 / 错误地在最后一步加噪（同一批初始噪声）"),
    ("sampling_steps", "samples_sampling_steps.png", "消融④ 采样步数：1000 / 200 / 50 步均匀跳步（同一批初始噪声，同一模型权重）"),
    ("prediction_target", "samples_prediction_target.png", "消融⑤ 预测目标：预测 ε vs 预测 x0（同一批初始噪声，各 8 个样本）"),
]


# =====================================================================
# 【外围工程：AI生成，了解调用接口即可】 选择 / 运行单个实验
# =====================================================================
def select_specs(all_specs: List[Dict[str, Any]], only: Optional[Sequence[str]]) -> List[Dict[str, Any]]:
    """按组名或实验名筛选；任何子集都会自动带上 baseline_8ep（采样型消融需要它的权重）。"""
    if not only:
        return list(all_specs)
    keys = {s.strip() for s in only if s.strip()}
    chosen = [sp for sp in all_specs if sp["name"] in keys or sp["group"] in keys or sp.get("group_label") in keys]
    if not chosen:
        raise SystemExit(f"--only 没有匹配到任何实验：{sorted(keys)}；可选组/实验名见 --list")
    if all(sp["name"] != "baseline_8ep" for sp in chosen):
        base = next(sp for sp in all_specs if sp["name"] == "baseline_8ep")
        chosen = [base] + chosen
    return chosen


def run_one_spec(spec: Dict[str, Any], device, force: bool = False) -> None:
    name = spec["name"]
    cfg = get_experiment_config(name)
    out_dir = ensure_dir(resolve_path(cfg["output_dir"]))
    ckpt_path = out_dir / "checkpoint.pt"

    print("\n" + "=" * 72, flush=True)
    print(f"[{name}] {spec['label']}  |  改动：{spec['changed']}", flush=True)
    print("=" * 72, flush=True)

    if spec.get("train", False):
        have = ckpt_path.exists() and (out_dir / "train_metrics.json").exists()
        if force or not have:
            set_seed(int(cfg["seed"]))
            train_experiment(cfg, device)
        else:
            print("  ↳ 检测到已训练的 checkpoint 与指标，跳过训练（需要重训请加 --force）", flush=True)
    else:
        print(f"  ↳ 采样型消融：沿用 {spec.get('base_checkpoint', 'baseline_8ep')} 的权重，不重新训练", flush=True)

    model, diffusion, ckpt, used_ckpt = load_model_for_sampling(cfg, device)
    print(f"  ↳ 加载权重：{used_ckpt}", flush=True)
    images, info = generate_samples(model, diffusion, cfg, device, out_dir=out_dir, save_grid=True)
    np.save(out_dir / "samples.npy", images.astype(np.float32))
    sample_metrics = {
        "experiment": name,
        "label": spec["label"],
        "changed": spec["changed"],
        **info,
    }
    save_json(sample_metrics, out_dir / "sample_metrics.json")
    print(
        f"  ↳ 采样完成：{info['num_sampling_steps_used']} 步 / {info['reverse_mode']} / "
        f"{info['sampling_seconds']:.2f}s | 清晰度 {info['sharpness_mean_abs_laplacian']:.3f} | "
        f"对比度 {info['contrast_mean_std_01']:.3f} | 多样性 {info['diversity_mean_pairwise_l2']:.1f}",
        flush=True,
    )


# =====================================================================
# 【外围工程：AI生成，了解调用接口即可】 汇总表、对比图
# =====================================================================
def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def collect_rows(all_specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """读取每个实验的指标，拼成统一对比表的行（缺失的实验跳过）。"""
    rows: List[Dict[str, Any]] = []
    for spec in all_specs:
        name = spec["name"]
        cfg = get_experiment_config(name)
        out_dir = resolve_path(cfg["output_dir"])
        sm = _load_json(out_dir / "sample_metrics.json")
        if sm is None:
            continue
        is_train = bool(spec.get("train", False))
        if is_train:
            tm = _load_json(out_dir / "train_metrics.json")
            if tm is None:
                continue
            base_name = name
        else:
            base_name = spec.get("base_checkpoint", "baseline_8ep")
            base_cfg = get_experiment_config(base_name)
            tm = _load_json(resolve_path(base_cfg["output_dir"]) / "train_metrics.json")
            if tm is None:
                continue
        target = tm.get("prediction_type", "epsilon")
        row = {
            "group": spec.get("group", ""),
            "group_label": spec.get("group_label", ""),
            "experiment": name,
            "short": SHORT.get(name, name),
            "label": spec.get("label", name),
            "changed": spec.get("changed", ""),
            "kind": "train" if is_train else "sample_only",
            "inherited_weights": "" if is_train else base_name,
            "loss_target": target,
            "final_loss": float(tm["loss"]["final_mean"]),
            "initial_loss": float(tm["loss"]["initial_mean"]),
            "train_steps": int(tm["training"]["global_steps"]),
            "train_epochs": int(tm["training"]["epochs"]),
            "train_time_sec": float(tm["training"]["elapsed_sec"]) if is_train else "",
            "params": int(tm["model"]["params_total"]),
            "schedule": tm.get("schedule", cfg["diffusion"].get("schedule", "linear")),
            "use_time_embedding": bool(tm.get("use_time_embedding", True)),
            "prediction_type": target,
            "reverse_mode": sm.get("reverse_mode", "stochastic"),
            "sampling_steps_planned": int(sm.get("num_sampling_steps_requested", cfg["diffusion"]["num_timesteps"])),
            "sampling_steps_used": int(sm.get("num_sampling_steps_used", cfg["diffusion"]["num_timesteps"])),
            "sampling_seconds": float(sm["sampling_seconds"]),
            "sample_ms": float(sm["sampling_seconds"]) * 1000.0,
            "sharpness": float(sm["sharpness_mean_abs_laplacian"]),
            "contrast": float(sm["contrast_mean_std_01"]),
            "saturation": float(sm["saturation_ratio"]),
            "diversity": float(sm["diversity_mean_pairwise_l2"]),
            "low_contrast_tiles": int(sm["low_contrast_tiles_std_lt_0.10"]),
            "color": GROUP_COLORS.get(spec.get("group", ""), "#1f6f66"),
        }
        rows.append(row)
    return rows


CSV_COLUMNS = [
    "group", "group_label", "experiment", "label", "changed", "kind", "inherited_weights",
    "loss_target", "final_loss", "initial_loss", "train_steps", "train_epochs", "train_time_sec",
    "params", "schedule", "use_time_embedding", "prediction_type", "reverse_mode",
    "sampling_steps_planned", "sampling_steps_used", "sampling_seconds", "sample_ms",
    "sharpness", "contrast", "saturation", "diversity", "low_contrast_tiles",
]


def write_comparison_table(rows: List[Dict[str, Any]], out_dir: Path, budget_epochs: int = 8) -> None:
    # ---- CSV ----
    csv_path = out_dir / "comparison_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # ---- Markdown（便于直接贴到报告 / GitHub） ----
    lines = [
        "# 消融实验统一对比表",
        "",
        f"- 固定预算：seed=42，batch=128，训练 {budget_epochs} epoch = 3744 步（训练型实验）；采样 64 张，初始噪声 seed=123。",
        "- `final_loss` 是各实验**自己的训练目标**在最后 100 步的平均；ε 与 x₀ 的目标量纲不同，两者不可直接比大小（表中标 *）。",
        "- 清晰度 = 生成图平均 |Laplacian|；对比度 = 每图标准差均值；多样性 = 64 张图两两平均 L2 距离；饱和度 = 接近 0/1 的像素占比。它们只是 FID/人工评分的轻量代理。",
        "- 采样型消融（③④）不重新训练，沿用 `baseline_8ep` 的权重。",
        "",
        "| 组 | 实验 | 唯一改动 | 最终 loss | 训练耗时(s) | 反向模式 | 采样步数 | 采样耗时(s) | 清晰度 | 对比度 | 多样性 | 饱和度 | 低对比图数 |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        loss_txt = f"{r['final_loss']:.4f}" + ("*" if r["loss_target"] == "x0" else "")
        if r["kind"] == "sample_only":
            loss_txt += "（沿用）"
            train_txt = "—"
        else:
            train_txt = f"{r['train_time_sec']:.1f}"
        lines.append(
            f"| {r['group_label']} | {r['short']}（`{r['experiment']}`） | {r['changed']} | {loss_txt} | {train_txt} | "
            f"{r['reverse_mode']} | {r['sampling_steps_used']} | {r['sampling_seconds']:.2f} | {r['sharpness']:.3f} | "
            f"{r['contrast']:.3f} | {r['diversity']:.1f} | {r['saturation']:.3f} | {r['low_contrast_tiles']} |"
        )
    lines += [
        "",
        "> 指标定义与解读见讲义第 6 章；`*` 表示预测目标是 x₀，损失与 ε 目标的数值不可直接比较。",
        "",
    ]
    (out_dir / "comparison_table.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  ↳ 写出 {csv_path}", flush=True)
    print(f"  ↳ 写出 {out_dir / 'comparison_table.md'}", flush=True)


def make_figures(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    by_name = {r["experiment"]: r for r in rows}

    # ---- 1) loss 曲线叠加（只放 ε 目标、重新训练的实验，纵轴才可比） ----
    curves: Dict[str, Any] = {}
    for name in ("baseline_8ep", "no_time_embedding", "cosine_schedule"):
        if name not in by_name:
            continue
        csv_path = out_dir / name / "loss.csv"
        if not csv_path.exists():
            continue
        steps, losses = [], []
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                steps.append(int(row["step"]))
                losses.append(float(row["loss"]))
        curves[SHORT.get(name, name)] = (steps, losses)
    if curves:
        plot_loss_curves_overlay(curves, out_dir / "loss_curves_overlay.png")
        print("  ↳ 写出", out_dir / "loss_curves_overlay.png", flush=True)

    # ---- 2) 每组并排样本图（同一个初始噪声 seed=123，每行取前 8 张） ----
    for group, filename, title in GROUP_FIGURES:
        group_rows = [r for r in rows if r["group"] == group or r["experiment"] == "baseline_8ep"]
        # 只保留该组自身 + 基线，并保持配置中的顺序（基线在最前）
        names_order = ["baseline_8ep"] + [r["experiment"] for r in rows if r["group"] == group and r["experiment"] != "baseline_8ep"]
        strip = []
        for name in names_order:
            if name not in by_name or (name != "baseline_8ep" and by_name[name]["group"] != group):
                continue
            npy = out_dir / name / "samples.npy"
            if not npy.exists():
                continue
            imgs = np.load(npy)[:8]
            r = by_name[name]
            loss_txt = f"{r['final_loss']:.4f}" + ("*" if r["loss_target"] == "x0" else "")
            note = f"loss {loss_txt} · 清晰度 {r['sharpness']:.3f}"
            if group == "reverse_noise":
                note = f"{r['reverse_mode']} · 清晰度 {r['sharpness']:.3f} · 对比度 {r['contrast']:.3f}"
            elif group == "sampling_steps":
                note = f"{r['sampling_steps_used']} 步 · {r['sampling_seconds']:.2f}s · 清晰度 {r['sharpness']:.3f}"
            strip.append((SHORT.get(name, name), imgs, note))
        if strip:
            plot_comparison_strip(strip, out_dir / filename, title=title)
            print("  ↳ 写出", out_dir / filename, flush=True)

    # ---- 3) 指标总览柱状图 ----
    if rows:
        plot_metrics_overview(rows, out_dir / "metrics_overview.png")
        print("  ↳ 写出", out_dir / "metrics_overview.png", flush=True)


def build_report(all_specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out_dir = ensure_dir(ABLATION_DIR)
    rows = collect_rows(all_specs)
    if not rows:
        print("还没有任何消融实验结果；请先运行 python -m src.ablation", flush=True)
        return rows
    write_comparison_table(rows, out_dir)
    make_figures(rows, out_dir)
    # 控制台摘要
    print("\n===== 消融实验汇总（节选）=====", flush=True)
    for r in rows:
        loss_txt = f"{r['final_loss']:.4f}" + ("*" if r["loss_target"] == "x0" else "")
        extra = "（沿用基线权重）" if r["kind"] == "sample_only" else ""
        print(
            f"  {r['short']:10s} loss={loss_txt:9s} sharpness={r['sharpness']:.3f} "
            f"diversity={r['diversity']:.1f} sample={r['sampling_seconds']:.2f}s "
            f"[{r['reverse_mode']}, {r['sampling_steps_used']} steps] {extra}",
            flush=True,
        )
    return rows


def run_ablation(only: Optional[Sequence[str]] = None, force: bool = False, report_only: bool = False,
                 device_str: Optional[str] = None, specs_subset: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    raw = get_ablation_specs()
    all_specs = raw["experiments"]
    if not report_only:
        selected = specs_subset if specs_subset is not None else select_specs(all_specs, only)
        device = resolve_device(device_str or "auto")
        t0 = time.perf_counter()
        print(f"设备：{device} | 本次要运行的实验：{[sp['name'] for sp in selected]}", flush=True)
        for spec in selected:
            run_one_spec(spec, device, force=force)
        print(f"\n全部运行结束，用时 {time.perf_counter() - t0:.1f}s", flush=True)
    return build_report(all_specs)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="DDPM 5 组消融实验（训练 + 采样 + 对比表/图）")
    parser.add_argument("--only", default=None, help="只跑某一组或某几个实验，逗号分隔，例如 time_embedding,reverse_noise")
    parser.add_argument("--force", action="store_true", help="忽略已存在的 checkpoint，强制重新训练")
    parser.add_argument("--report-only", action="store_true", help="不跑实验，只重新生成对比表与图")
    parser.add_argument("--list", action="store_true", help="列出所有消融实验名与分组")
    parser.add_argument("--device", default=None, help="auto / cuda / cpu")
    args = parser.parse_args(argv)

    if args.list:
        print("分组与实验：")
        for grp in sorted({sp["group"] for sp in get_ablation_specs()["experiments"]}, key=lambda g: g):
            names = [sp["name"] for sp in get_ablation_specs()["experiments"] if sp["group"] == grp]
            print(f"  {grp:18s} ({get_experiment_config(names[0])['group_label']}): {', '.join(names)}")
        return

    only = [s for s in args.only.split(",")] if args.only else None
    run_ablation(only=only, force=args.force, report_only=args.report_only, device_str=args.device)


if __name__ == "__main__":
    main()
