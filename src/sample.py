"""加载训练好的 checkpoint，生成基础实验的全部图表与指标（也可单独采样任意配置）。

用法：
    python -m src.sample --config baseline
    python src/sample.py --config baseline          # PyCharm 里可直接右键 Run
    python -m src.sample --config baseline --checkpoint outputs/baseline/checkpoint.pt

产出（outputs/baseline/）：
    forward_noising.png    同一张图在不同 t 的前向加噪网格
    samples.png            64 张从纯噪声采样的生成图（8×8）
    sampling_progress.png  4 个样本的反向去噪过程（8 个时间截面）
    loss_by_timestep.png   训练后模型逐 t 的噪声预测 MSE
    sample_metrics.json    采样耗时、图像质量代理指标、前向各 t 统计
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_experiment_config
from src.data import load_image_batch
from src.diffusion import GaussianDiffusion
from src.metrics import compute_image_metrics
from src.model import build_model
from src.utils import (
    ensure_dir,
    load_config,
    resolve_device,
    resolve_path,
    save_json,
    set_seed,
)
from src.visualize import (
    plot_forward_noising,
    plot_loss_by_timestep,
    plot_sample_grid,
    plot_sampling_progress,
    to_display,
)


# =====================================================================
# 【外围工程：AI生成，了解调用接口即可】 配置 → 调度表 / 模型 / checkpoint
# =====================================================================
def build_diffusion_from_config(config: Dict[str, Any], device: torch.device) -> GaussianDiffusion:
    diff_cfg = config["diffusion"]
    return GaussianDiffusion(
        num_timesteps=diff_cfg["num_timesteps"],
        schedule=diff_cfg.get("schedule", "linear"),
        beta_start=diff_cfg["beta_start"],
        beta_end=diff_cfg["beta_end"],
        cosine_s=diff_cfg.get("cosine_s", 0.008),
        device=str(device),
    )


def get_prediction_type(config: Dict[str, Any]) -> str:
    return config["model"].get("prediction_type", "epsilon")


def resolve_checkpoint_path(config: Dict[str, Any], checkpoint: Optional[str] = None) -> Path:
    """定位要加载的 checkpoint：采样型消融实验自动使用基线权重。"""
    if checkpoint:
        return resolve_path(checkpoint)
    if config.get("is_ablation") and not config.get("train_experiment", False):
        base_name = config.get("base_checkpoint", "baseline_8ep")
        base_cfg = get_experiment_config(base_name)
        return resolve_path(base_cfg["output_dir"]) / "checkpoint.pt"
    return resolve_path(config["output_dir"]) / "checkpoint.pt"


def load_model_for_sampling(
    config: Dict[str, Any],
    device: torch.device,
    checkpoint: Optional[str] = None,
) -> Tuple[torch.nn.Module, GaussianDiffusion, Dict[str, Any], Path]:
    """构造模型与调度表，并加载训练好的权重（eval 模式）。"""
    diffusion = build_diffusion_from_config(config, device)
    ckpt_path = resolve_checkpoint_path(config, checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"找不到 checkpoint：{ckpt_path}\n请先运行训练：python -m src.train --config baseline"
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(config["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, diffusion, ckpt, ckpt_path


# =====================================================================
# 【外围工程】 1) 前向加噪可视化
# =====================================================================
@torch.no_grad()
def run_forward_visualization(
    diffusion: GaussianDiffusion,
    config: Dict[str, Any],
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """固定一张测试图 x_0 与同一份噪声 ε，展示不同 t 下的 x_t（2×4 网格）。"""
    vis = config["visual"]
    steps: List[int] = [int(t) for t in vis["forward_timesteps"]]

    x_0, labels = load_image_batch(
        resolve_path(config["data_dir"]), num_images=1, train=False, start=int(vis["forward_image_index"])
    )
    label = int(labels[0])
    x_0 = x_0.to(device)

    gen = torch.Generator(device="cpu").manual_seed(int(vis["forward_noise_seed"]))
    noise = torch.randn(x_0.shape, generator=gen).to(device)

    t_vec = torch.tensor(steps, dtype=torch.long, device=device)
    x_t_all = diffusion.q_sample(x_0.repeat(len(steps), 1, 1, 1), t_vec, noise.repeat(len(steps), 1, 1, 1))
    images = to_display(x_t_all)
    alpha_bars = [float(diffusion.alpha_bar[t]) for t in steps]

    rows = []
    flat_x0 = images[0].ravel().astype(np.float64)
    for i, t in enumerate(steps):
        ab = alpha_bars[i]
        flat_xt = images[i].ravel().astype(np.float64)
        rows.append(
            {
                "t": t,
                "alpha_bar": ab,
                "sqrt_alpha_bar": float(np.sqrt(ab)),
                "sqrt_one_minus_alpha_bar": float(np.sqrt(1.0 - ab)),
                "snr": float(ab / (1.0 - ab)),
                "x_t_mean": float(flat_xt.mean()),
                "x_t_std": float(flat_xt.std()),
                "corr_with_x0": float(np.corrcoef(flat_xt, flat_x0)[0, 1]),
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


# =====================================================================
# 【外围工程】 2) 采样网格 + 指标（消融实验也复用这个函数）
# =====================================================================
@torch.no_grad()
def generate_samples(
    model: torch.nn.Module,
    diffusion: GaussianDiffusion,
    config: Dict[str, Any],
    device: torch.device,
    out_dir: Optional[Path] = None,
    save_grid: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """按 config['sample'] 的设置生成 num_samples 张图，返回 ([0,1] 图像数组, 指标字典)。"""
    s = config["sample"]
    prediction_type = get_prediction_type(config)
    n = int(s["num_samples"])
    num_steps = int(s.get("num_sampling_steps", diffusion.num_timesteps))
    reverse_mode = s.get("reverse_mode", "stochastic")
    timesteps = diffusion.sampling_timesteps(num_steps)

    t0 = time.perf_counter()
    samples, _ = diffusion.p_sample_loop(
        model,
        (n, 1, 28, 28),
        seed=int(s["seed"]),
        num_sampling_steps=num_steps,
        reverse_mode=reverse_mode,
        prediction_type=prediction_type,
    )
    sample_sec = time.perf_counter() - t0
    images = to_display(samples)

    if save_grid and out_dir is not None:
        plot_sample_grid(images, rows=int(s["grid_rows"]), cols=int(s["grid_cols"]), path=out_dir / "samples.png")

    info: Dict[str, Any] = {
        "num_samples": n,
        "grid": [int(s["grid_rows"]), int(s["grid_cols"])],
        "seed": int(s["seed"]),
        "num_sampling_steps_requested": num_steps,
        "num_sampling_steps_used": len(timesteps),
        "reverse_mode": reverse_mode,
        "prediction_type": prediction_type,
        "sampling_seconds": round(sample_sec, 3),
        "ms_per_reverse_step": round(sample_sec / len(timesteps) * 1000.0, 2),
    }
    info.update(compute_image_metrics(images))
    return images, info


# =====================================================================
# 【外围工程】 3) 反向去噪过程
# =====================================================================
@torch.no_grad()
def run_sampling_progress(
    model: torch.nn.Module,
    diffusion: GaussianDiffusion,
    config: Dict[str, Any],
    out_dir: Path,
) -> Dict[str, Any]:
    """固定 4 个样本，记录反向循环在若干时间截面的状态，画成去噪过程图。"""
    p = config["sample"]
    n = int(p["progress_samples"])
    record_steps = [int(t) for t in p["progress_record_steps"]]
    num_steps = int(p.get("num_sampling_steps", diffusion.num_timesteps))

    _, frames = diffusion.p_sample_loop(
        model,
        (n, 1, 28, 28),
        seed=int(p["progress_seed"]),
        record_steps=record_steps,
        num_sampling_steps=num_steps,
        reverse_mode=p.get("reverse_mode", "stochastic"),
        prediction_type=get_prediction_type(config),
    )

    columns = []
    if 999 in frames:
        columns.append(("$x_T$\n(t = 999)", to_display(frames[999])[:n]))
    for t in record_steps:
        if t == 999 or t not in frames:
            continue
        columns.append((f"t = {t}", to_display(frames[t])[:n]))
    columns.append(("$x_0$\n(生成结果)", to_display(frames["x_0"])[:n]))

    plot_sampling_progress(
        columns,
        path=out_dir / "sampling_progress.png",
        title="反向采样过程 $p_\\theta(x_{t-1} \\vert x_t)$：从纯噪声 $x_T$ 逐步去噪到 $x_0$（同一批 4 个样本，固定随机种子）",
    )
    trace = [{"stage": label.split("\n")[0].replace("$", "").replace("\\", ""), "pixel_std_01": float(imgs.std())} for label, imgs in columns]
    return {"num_samples": n, "seed": int(p["progress_seed"]), "record_steps": record_steps, "stages": trace}


# =====================================================================
# 【外围工程】 4) 按时间步的损失（基础实验专用）
# =====================================================================
@torch.no_grad()
def run_loss_by_timestep(
    model: torch.nn.Module,
    diffusion: GaussianDiffusion,
    config: Dict[str, Any],
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    e = config["evaluation"]
    n = int(e["num_images"])
    x_0, _ = load_image_batch(resolve_path(config["data_dir"]), num_images=n, train=False, start=0)
    x_0 = x_0.to(device)
    gen = torch.Generator(device="cpu").manual_seed(int(e["seed"]))
    epsilon = torch.randn(x_0.shape, generator=gen).to(device)

    t_values, mse_values, alpha_bars = [], [], []
    for t in range(diffusion.num_timesteps):
        t_vec = torch.full((n,), t, dtype=torch.long, device=device)
        x_t = diffusion.q_sample(x_0, t_vec, epsilon)
        eps_hat = model(x_t, t_vec)
        mse_values.append(float(F.mse_loss(eps_hat, epsilon).item()))
        t_values.append(t)
        alpha_bars.append(float(diffusion.alpha_bar[t]))

    import csv

    with open(out_dir / "loss_by_timestep.csv", "w", newline="", encoding="utf-8") as f:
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


# =====================================================================
# 【外围工程】 基础实验主流程
# =====================================================================
def run_sampling_pipeline(
    config: Dict[str, Any],
    device: torch.device,
    checkpoint: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir = ensure_dir(resolve_path(config["output_dir"]))
    model, diffusion, ckpt, ckpt_path = load_model_for_sampling(config, device, checkpoint)
    print(f"loaded checkpoint: {ckpt_path} (epoch={ckpt.get('epoch')}, step={ckpt.get('global_step')})", flush=True)

    print("[1/4] 前向加噪示意 ...", flush=True)
    forward_info = run_forward_visualization(diffusion, config, device, out_dir)

    s = config["sample"]
    print(
        f"[2/4] 反向采样 {s['num_samples']} 张：reverse_mode={s.get('reverse_mode', 'stochastic')}, "
        f"采样步数={s.get('num_sampling_steps', diffusion.num_timesteps)}, "
        f"目标={get_prediction_type(config)} ...",
        flush=True,
    )
    _, sample_info = generate_samples(model, diffusion, config, device, out_dir)
    print(f"      sampling: {sample_info['sampling_seconds']} s ({sample_info['ms_per_reverse_step']} ms/步)", flush=True)

    print("[3/4] 反向采样过程记录 ...", flush=True)
    progress_info = run_sampling_progress(model, diffusion, config, out_dir)

    print("[4/4] 按时间步统计噪声预测损失（1000 个 t）...", flush=True)
    loss_t_info = run_loss_by_timestep(model, diffusion, config, device, out_dir)

    metrics = {
        "experiment": config.get("name", "baseline"),
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_global_step": ckpt.get("global_step"),
        "forward_noising": forward_info,
        "samples": sample_info,
        "sampling_progress": progress_info,
        "loss_by_timestep": loss_t_info,
    }
    save_json(metrics, out_dir / "sample_metrics.json")
    print("\n===== 采样与可视化完成 =====")
    for name in ("forward_noising.png", "samples.png", "sampling_progress.png", "loss_by_timestep.png"):
        print("  saved:", out_dir / name)
    return metrics


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="生成 DDPM 基础实验的采样图表与指标")
    parser.add_argument("--config", default="baseline", help="实验名（默认 baseline）或 JSON 路径")
    parser.add_argument("--checkpoint", default=None, help="可选：手动指定 checkpoint 路径")
    parser.add_argument("--device", default=None, help="auto / cuda / cpu；默认读取配置")
    args = parser.parse_args(argv)

    config = get_experiment_config(args.config) if not str(args.config).endswith(".json") else load_config(args.config)
    set_seed(int(config["seed"]))
    device = resolve_device(args.device or config.get("device", "auto"))
    run_sampling_pipeline(config, device, args.checkpoint)


if __name__ == "__main__":
    main()
