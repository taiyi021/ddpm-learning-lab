"""实验可视化：统一样式，生成讲义中使用的全部图表（保存到 outputs/）。

图表配色与 PDF 讲义一致：墨绿（主色）+ 琥珀（强调）+ 浅灰绿网格。
所有图都用微软雅黑 / Noto Sans SC 渲染中文，避免中文变成方框。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # 无界面后端：只保存图片，不弹窗
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- 配色
INK = "#1f2d2b"
MUTED = "#5f716e"
TEAL = "#1f6f66"
AMBER = "#c07a3e"
GRID = "#dfe8e5"
SOFT = "#eef4f2"
PAPER = "#ffffff"


def setup_style() -> None:
    """统一 matplotlib 字体、字号、配色。"""
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
            "font.family": "sans-serif",
            "axes.unicode_minus": False,  # 负号正常显示
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#93a6a2",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 220,
            "figure.dpi": 110,
        }
    )


def to_display(images) -> np.ndarray:
    """把 [-1, 1] 的图片张量/数组转换为 [0, 1] 的 numpy 数组，形状 (N, H, W)。"""
    arr = images.detach().cpu().numpy() if hasattr(images, "detach") else np.asarray(images)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        arr = arr[None]
    return np.clip((arr + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)


def _fmt_alpha(value: float) -> str:
    """ᾱ_t 的显示格式：大值保留 4 位小数，小值用科学计数法。"""
    return f"{value:.4f}" if value >= 0.01 else f"{value:.2e}"


# ================================================================ 1. 前向加噪示意
def plot_forward_noising(
    images: Sequence[np.ndarray],
    timesteps: Sequence[int],
    alpha_bars: Sequence[float],
    path: Path,
    title: str,
) -> None:
    """同一张干净图片在不同时间步 t 的加噪结果（2 行 × 4 列，平板阅读字号）。"""
    setup_style()
    n = len(timesteps)
    n_cols = 4 if n > 4 else n
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8.4, 2.42 * n_rows + 0.45), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, img, t, ab in zip(axes, images, timesteps, alpha_bars):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(
            f"t = {t}    " + r"$\bar{\alpha}_t$ = " + _fmt_alpha(ab),
            fontsize=10.5,
            fontweight="normal",
            pad=6,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#b8c7c3")
            spine.set_linewidth(0.8)
    for ax in axes[len(images):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


# ================================================================ 2. 训练损失曲线
def moving_average(values: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (滑动平均, 对应的原始下标)。"""
    values = np.asarray(values, dtype=np.float64)
    if window <= 1 or len(values) < window:
        return values.copy(), np.arange(len(values))
    kernel = np.ones(window) / window
    smoothed = np.convolve(values, kernel, mode="valid")
    offset = window // 2
    indices = np.arange(len(values))[offset : offset + len(smoothed)]
    return smoothed, indices


def plot_loss_curve(
    steps: Sequence[int],
    losses: Sequence[float],
    path: Path,
    first_window: int = 20,
    last_window: int = 100,
    smooth_window: int = 50,
    title: str = "训练损失曲线：每个 step 随机采样 (t, ε) 计算 MSE",
) -> None:
    """原始每步损失（浅色）+ 滑动平均（深色）+ 局部放大插图。"""
    setup_style()
    steps = np.asarray(steps)
    losses = np.asarray(losses, dtype=np.float64)
    first = float(losses[:first_window].mean())
    last = float(losses[-last_window:].mean())
    smoothed, smooth_idx = moving_average(losses, smooth_window)
    smooth_steps = steps[smooth_idx]

    fig, ax = plt.subplots(figsize=(8.4, 4.5), constrained_layout=True)
    ax.plot(steps, losses, color=AMBER, alpha=0.22, linewidth=0.8, label="每步损失（单个 batch）")
    ax.plot(smooth_steps, smoothed, color=TEAL, linewidth=2.2, label=f"滑动平均（窗口 {smooth_window} 步）")
    ax.axhline(last, color=TEAL, linestyle=(0, (4, 3)), linewidth=1.0, alpha=0.75)
    ax.set_xlabel("训练步数 step（batch 数）")
    ax.set_ylabel(r"MSE 损失 $\|\varepsilon - \varepsilon_\theta(x_t, t)\|^2$ / 元素数", fontsize=10)
    ax.set_title(title, fontsize=12)
    ax.set_xlim(steps[0], steps[-1])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.legend(loc="upper right", frameon=False, fontsize=9.2)
    ax.tick_params(labelsize=9.5)

    # 起点 / 终点注释
    ax.annotate(
        f"前 {first_window} 步平均：{first:.3f}",
        xy=(steps[first_window - 1], first),
        xytext=(0.035, 0.80),
        textcoords="axes fraction",
        fontsize=10,
        color=AMBER,
        arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.9, alpha=0.7),
    )
    ax.text(
        0.985,
        0.055,
        f"最后 {last_window} 步平均：{last:.4f}（下降 {(first - last) / first * 100:.1f}%）",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        color=TEAL,
    )

    # 右下角插图：放大训练末段，展示后期缓慢收敛
    inset = ax.inset_axes([0.60, 0.31, 0.37, 0.33])
    zoom_start = int(len(steps) * 0.45)
    inset.plot(steps[zoom_start:], losses[zoom_start:], color=AMBER, alpha=0.28, linewidth=0.7)
    zoom_smooth, zoom_idx = moving_average(losses[zoom_start:], max(20, smooth_window // 2))
    inset.plot(steps[zoom_start:][zoom_idx], zoom_smooth, color=TEAL, linewidth=1.8)
    inset.set_title("后半程放大", fontsize=9, fontweight="normal", color=MUTED, pad=3)
    inset.tick_params(labelsize=7.5, colors=MUTED)
    inset.grid(axis="y", color=GRID, linewidth=0.7)
    inset.set_ylim(bottom=0)
    for spine in ("top", "right"):
        inset.spines[spine].set_visible(False)
    ax.indicate_inset_zoom(inset, edgecolor=MUTED, alpha=0.55)

    fig.savefig(path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


# ================================================================ 3. 采样结果网格
def plot_sample_grid(images: np.ndarray, rows: int, cols: int, path: Path) -> None:
    """rows × cols 的生成样本网格（无坐标轴、无标题，便于直接嵌入讲义）。"""
    setup_style()
    images = np.asarray(images)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * 1.02, rows * 1.02),
        gridspec_kw={"wspace": 0.05, "hspace": 0.05},
    )
    axes = np.atleast_2d(axes)
    for i, ax in enumerate(axes.flat):
        if i < len(images):
            ax.imshow(images[i], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ================================================================ 4. 反向采样过程
def plot_sampling_progress(
    columns: Sequence[Tuple[str, np.ndarray]],
    path: Path,
    title: str,
) -> None:
    """columns: [(列标题, 图像数组 (rows, 28, 28)，值域 [0,1]), ...]，按列展示反向去噪过程。"""
    setup_style()
    n_rows = columns[0][1].shape[0]
    n_cols = len(columns)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(n_cols * 1.0 + 0.3, n_rows * 1.0 + 0.95),
        gridspec_kw={"wspace": 0.07, "hspace": 0.07},
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)
    for c, (label, imgs) in enumerate(columns):
        axes[0, c].set_title(label, fontsize=9.6, fontweight="normal", pad=5, linespacing=1.25)
        for r in range(n_rows):
            ax = axes[r, c]
            ax.imshow(imgs[r], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#c3d0cd")
                spine.set_linewidth(0.6)
    fig.suptitle(title, fontsize=11.8, fontweight="bold")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ================================================================ 5. 训练过程快照
def plot_training_progress(
    snapshots: Dict[int, np.ndarray],
    path: Path,
    cols: int = 6,
    max_rows: int = 8,
    steps_per_epoch: int = 0,
) -> None:
    """每个 epoch 结束时的固定噪声采样快照：行 = epoch，列 = 同一个样本。"""
    setup_style()
    epochs = sorted(snapshots.keys())
    if len(epochs) > max_rows:
        pick = np.linspace(0, len(epochs) - 1, max_rows).round().astype(int)
        epochs = [epochs[i] for i in sorted(set(pick.tolist()))]
    n_rows = len(epochs)
    fig, axes = plt.subplots(
        n_rows,
        cols,
        figsize=(cols * 1.02 + 1.0, n_rows * 1.02 + 0.15),
        gridspec_kw={"wspace": 0.06, "hspace": 0.06},
    )
    axes = np.atleast_2d(axes)
    for r, epoch in enumerate(epochs):
        imgs = snapshots[epoch][:cols]
        for c in range(cols):
            ax = axes[r, c]
            ax.imshow(imgs[c], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        label = f"epoch {epoch}" + (f"\n第 {epoch * steps_per_epoch} 步" if steps_per_epoch else "")
        axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9.5, labelpad=10, color=INK)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ================================================================ 6. 按时间步的损失
def plot_loss_by_timestep(
    t_values: Sequence[int],
    mse_values: Sequence[float],
    path: Path,
) -> None:
    """训练后的模型在不同时间步 t 上的噪声预测 MSE（固定 256 张 MNIST 测试图）。"""
    setup_style()
    t_values = np.asarray(t_values)
    mse_values = np.asarray(mse_values, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8.4, 4.2), constrained_layout=True)
    ax.plot(t_values, mse_values, color=TEAL, linewidth=2.0)
    ax.fill_between(t_values, 0, mse_values, color=TEAL, alpha=0.10)
    ax.set_xlim(0, t_values[-1])
    ax.set_ylim(0, float(mse_values.max()) * 1.18)
    ax.set_xlabel("时间步下标 t（0 最干净，999 最吵）", fontsize=10)
    ax.set_ylabel("MSE 损失（256 张固定测试图）", fontsize=10)
    ax.set_title("训练后模型在不同时间步 t 上的噪声预测损失", fontsize=12)
    ax.tick_params(labelsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.9)

    # 标出几个关键时刻
    marks = [0, 100, 250, 500, 999]
    for t_mark in marks:
        idx = int(np.argmin(np.abs(t_values - t_mark)))
        ax.scatter([t_values[idx]], [mse_values[idx]], s=24, color=AMBER, zorder=3)
        if t_mark == 0:
            offset, ha = (16, -16), "left"
        elif t_mark == 999:
            offset, ha = (-12, 16), "right"
        else:
            offset, ha = (0, 12), "center"
        ax.annotate(
            f"t={int(t_values[idx])}：{mse_values[idx]:.3f}",
            xy=(t_values[idx], mse_values[idx]),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=9.2,
            color=AMBER,
        )
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
