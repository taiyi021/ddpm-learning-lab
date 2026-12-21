"""加载训练好的 DDPM，生成讲义所需的实验图表与指标：

1. 前向加噪示意：同一张图在不同时间步 t 的加噪结果（不需要训练）
2. 反向采样结果：64 张从纯噪声生成的数字网格
3. 反向采样过程：同一个 batch 在 10 个时间截面的去噪变化
4. 按时间步的损失曲线：训练后的模型在 t=0..999 上的噪声预测 MSE

用法（在仓库根目录执行）：
    python -m src.sample --config configs/default.json --checkpoint outputs/checkpoint.pt
"""

from __future__ import annotations

import argparse
import csv
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_image_batch
from .diffusion import GaussianDiffusion
from .model import TinyUNet
from .utils import (
    PROJECT_ROOT,
    ensure_dir,
    load_config,
    resolve_device,
    resolve_path,
    save_json,
    set_seed,
)
from .visualize import (
    plot_forward_noising,
    plot_loss_by_timestep,
    plot_sample_grid,
    plot_sampling_progress,
    to_display,
)


@torch.no_grad()
def run_forward_visualization(
    diffusion: GaussianDiffusion,
    config: Dict[str, Any],
    device: torch.device,
    out_dir,
) -> Dict[str, Any]:
    """前向加噪：固定一张测试图 x_0 和同一份噪声 ε，展示不同 t 下的 x_t。"""
    vis = config["visual"]
    steps: List[int] = [int(t) for t in vis["forward_timesteps"]]
    data_dir = resolve_path(config["data_dir"])

    x_0, labels = load_image_batch(
        data_dir, num_images=1, train=False, start=int(vis["forward_image_index"])
    )
    label = int(labels[0])
    x_0 = x_0.to(device)

    # 同一份标准高斯噪声 ε（所有 t 共用；只有 ε 的系数 √(1-ᾱ_t) 随 t 变化）
    gen = torch.Generator(device="cpu").manual_seed(int(vis["forward_noise_seed"]))
    noise = torch.randn(x_0.shape, generator=gen).to(device)

    t_vec = torch.tensor(steps, dtype=torch.long, device=device)
    x_0_rep = x_0.repeat(len(steps), 1, 1, 1)
    noise_rep = noise.repeat(len(steps), 1, 1, 1)
    x_t_all = diffusion.q_sample(x_0_rep, t_vec, noise_rep)   # (len(steps), 1, 28, 28)

    images = to_display(x_t_all)
    alpha_bars = [float(diffusion.alpha_bar[t]) for t in steps]

    # 定量描述每个 t：ᾱ_t、信噪比 SNR、x_t 均值/标准差、与原图的相关系数
    rows = []
    flat_x0 = images[0].ravel().astype(np.float64)
    for i, t in enumerate(steps):
        ab = alpha_bars[i]
        flat_xt = images[i].ravel().astype(np.float64)
        corr = float(np.corrcoef(flat_xt, flat_x0)[0, 1])
        rows.append(
            {
                "t": t,
                "alpha_bar": ab,
                "sqrt_alpha_bar": float(np.sqrt(ab)),
                "sqrt_one_minus_alpha_bar": float(np.sqrt(1.0 - ab)),
                "snr": float(ab / (1.0 - ab)),
                "x_t_mean": float(flat_xt.mean()),
                "x_t_std": float(flat_xt.std()),
                "corr_with_x0": corr,
            }
        )

    plot_forward_noising(
        images=list(images),
        timesteps=steps,
        alpha_bars=alpha_bars,
        path=out_dir / "forward_noising.png",
        title=f"前向加噪 q(x_t | x_0)：同一张手写数字 “{label}” 在不同时间步 t 的加噪结果（固定同一份噪声 ε）",
    )
    return {"image_index": int(vis["forward_image_index"]), "label": label, "steps": rows}


@torch.no_grad()
def run_sample_grid(
    model: TinyUNet,
    diffusion: GaussianDiffusion,
    config: Dict[str, Any],
    out_dir,
) -> Dict[str, Any]:
    """从纯噪声采样 64 张图片（8×8 网格）。"""
    s = config["sample"]
    n = int(s["num_samples"])
    t0 = time.perf_counter()
    samples, _ = diffusion.p_sample_loop(model, (n, 1, 28, 28), seed=int(s["seed"]))
    sample_sec = time.perf_counter() - t0

    images = to_display(samples)
    plot_sample_grid(images, rows=int(s["grid_rows"]), cols=int(s["grid_cols"]), path=out_dir / "samples.png")

    per_image_std = images.reshape(n, -1).std(axis=1)
    return {
        "num_samples": n,
        "grid": [int(s["grid_rows"]), int(s["grid_cols"])],
        "seed": int(s["seed"]),
        "steps": diffusion.num_timesteps,
        "sampling_seconds": round(sample_sec, 2),
        "ms_per_reverse_step": round(sample_sec / diffusion.num_timesteps * 1000.0, 2),
        "pixel_mean_01": float(images.mean()),
        "pixel_std_01": float(images.std()),
        "per_image_std_min": float(per_image_std.min()),
        "per_image_std_mean": float(per_image_std.mean()),
        "low_contrast_tiles_std_lt_0.10": int((per_image_std < 0.10).sum()),
    }


@torch.no_grad()
def run_sampling_progress(
    model: TinyUNet,
    diffusion: GaussianDiffusion,
    config: Dict[str, Any],
    out_dir,
) -> Dict[str, Any]:
    """固定 4 个样本，记录反向循环在若干时间截面的状态，画成去噪过程图。"""
    p = config["sample"]
    n = int(p["progress_samples"])
    record_steps = [int(t) for t in p["progress_record_steps"]]

    _, frames = diffusion.p_sample_loop(
        model,
        (n, 1, 28, 28),
        seed=int(p["progress_seed"]),
        record_steps=record_steps,
    )

    columns = []
    if 999 in frames:
        columns.append(("$x_T$\n(t = 999)", to_display(frames[999])[:n]))
    for t in record_steps:
        if t == 999:
            continue
        columns.append((f"t = {t}", to_display(frames[t])[:n]))
    columns.append(("$x_0$\n(生成结果)", to_display(frames["x_0"])[:n]))

    plot_sampling_progress(
        columns,
        path=out_dir / "sampling_progress.png",
        title="反向采样过程 $p_\\theta(x_{t-1} \\vert x_t)$：从纯噪声 $x_T$ 逐步去噪到 $x_0$（同一批 4 个样本，固定随机种子）",
    )

    # 定量：每一步之后像素标准差的变化（噪声逐步被去掉，对比度逐渐恢复）
    trace = []
    for label, imgs in columns:
        name = label.split("\n")[0].replace("$", "").replace("\\", "")
        trace.append({"stage": name, "pixel_std_01": float(imgs.std())})
    return {
        "num_samples": n,
        "seed": int(p["progress_seed"]),
        "record_steps": record_steps,
        "stages": trace,
    }


@torch.no_grad()
def run_loss_by_timestep(
    model: TinyUNet,
    diffusion: GaussianDiffusion,
    config: Dict[str, Any],
    device: torch.device,
    out_dir,
) -> Dict[str, Any]:
    """在固定评估集上，逐个 t 计算模型预测噪声的 MSE：揭示“不同 t 难度不同”。"""
    e = config["evaluation"]
    n = int(e["num_images"])
    x_0, _ = load_image_batch(resolve_path(config["data_dir"]), num_images=n, train=False, start=0)
    x_0 = x_0.to(device)

    gen = torch.Generator(device="cpu").manual_seed(int(e["seed"]))
    epsilon = torch.randn(x_0.shape, generator=gen).to(device)

    t_values: List[int] = []
    mse_values: List[float] = []
    alpha_bars: List[float] = []
    for t in range(diffusion.num_timesteps):
        t_vec = torch.full((n,), t, dtype=torch.long, device=device)
        x_t = diffusion.q_sample(x_0, t_vec, epsilon)
        eps_hat = model(x_t, t_vec)
        mse_values.append(float(F.mse_loss(eps_hat, epsilon).item()))
        t_values.append(t)
        alpha_bars.append(float(diffusion.alpha_bar[t]))

    csv_path = out_dir / "loss_by_timestep.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "alpha_bar", "mse"])
        for t, ab, mse in zip(t_values, alpha_bars, mse_values):
            writer.writerow([t, f"{ab:.8f}", f"{mse:.6f}"])

    plot_loss_by_timestep(t_values, mse_values, out_dir / "loss_by_timestep.png")

    mse = np.asarray(mse_values)
    return {
        "num_images": n,
        "seed": int(e["seed"]),
        "mean_mse_all_t": float(mse.mean()),
        "mse_at": {str(t): float(mse[t]) for t in (0, 100, 250, 500, 750, 999)},
        "max_mse": float(mse.max()),
        "max_mse_t": int(mse.argmax()),
        "min_mse": float(mse.min()),
        "min_mse_t": int(mse.argmin()),
        "first_100_t_mean": float(mse[:100].mean()),
        "last_100_t_mean": float(mse[-100:].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 DDPM 实验图表与采样指标")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.json"))
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "outputs" / "checkpoint.pt"))
    parser.add_argument("--device", default=None, help="auto / cuda / cpu；默认读取配置")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config["seed"]))
    device = resolve_device(args.device or config.get("device", "auto"))
    out_dir = ensure_dir(resolve_path(config["output_dir"]))

    diff_cfg = config["diffusion"]
    diffusion = GaussianDiffusion(
        num_timesteps=diff_cfg["num_timesteps"],
        beta_start=diff_cfg["beta_start"],
        beta_end=diff_cfg["beta_end"],
        device=str(device),
    )

    # 加载训练好的噪声预测网络
    ckpt_path = resolve_path(args.checkpoint)
    checkpoint = torch.load(ckpt_path, map_location=device)
    model = TinyUNet(**config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"loaded checkpoint: {ckpt_path} (epoch={checkpoint.get('epoch')}, step={checkpoint.get('global_step')})", flush=True)

    # 1) 前向加噪示意（不依赖模型权重）
    print("\n[1/4] 前向加噪示意 ...", flush=True)
    forward_info = run_forward_visualization(diffusion, config, device, out_dir)

    # 2) 反向采样 64 张
    print("[2/4] 反向采样 64 张（1000 步）...", flush=True)
    sample_info = run_sample_grid(model, diffusion, config, out_dir)
    print(
        f"      sampling: {sample_info['sampling_seconds']} s / {sample_info['num_samples']} 张 "
        f"({sample_info['ms_per_reverse_step']} ms/步)",
        flush=True,
    )

    # 3) 反向采样过程（4 个样本 × 10 个截面）
    print("[3/4] 反向采样过程记录 ...", flush=True)
    progress_info = run_sampling_progress(model, diffusion, config, out_dir)

    # 4) 按时间步统计损失（1000 次前向）
    print("[4/4] 按时间步统计噪声预测损失（1000 个 t）...", flush=True)
    loss_t_info = run_loss_by_timestep(model, diffusion, config, device, out_dir)

    metrics = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_global_step": checkpoint.get("global_step"),
        "forward_noising": forward_info,
        "samples": sample_info,
        "sampling_progress": progress_info,
        "loss_by_timestep": loss_t_info,
    }
    save_json(metrics, out_dir / "sample_metrics.json")

    print("\n===== 采样与可视化完成 =====")
    for name in (
        "forward_noising.png",
        "samples.png",
        "sampling_progress.png",
        "loss_by_timestep.png",
    ):
        print("  saved:", out_dir / name)


if __name__ == "__main__":
    main()
