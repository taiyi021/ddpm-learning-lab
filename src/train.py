"""DDPM 训练循环（MNIST）。

用法（在仓库根目录执行）：
    python -m src.train --config configs/default.json

训练目标（DDPM 论文的简化损失，讲义式 (3.1)）：
    L_simple = E_{t ~ U{0..T-1}, x_0, ε ~ N(0,I)} [ ‖ ε − ε_θ(x_t, t) ‖² ]
其中 x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε，由 q_sample 一步算出。
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import build_train_loader
from .diffusion import GaussianDiffusion
from .model import TinyUNet, count_parameters
from .utils import (
    PROJECT_ROOT,
    ensure_dir,
    load_config,
    resolve_device,
    resolve_path,
    save_json,
    set_seed,
)
from .visualize import plot_loss_curve, plot_training_progress, to_display


def train(config: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """完整训练流程：数据 → 模型 → 逐步训练 → 快照采样 → 保存图表与指标。"""
    out_dir = ensure_dir(resolve_path(config["output_dir"]))
    diff_cfg = config["diffusion"]
    train_cfg = config["train"]
    sample_cfg = config["sample"]

    # ---- 1. 扩散调度表 + 噪声预测网络 + 优化器 --------------------------------
    diffusion = GaussianDiffusion(
        num_timesteps=diff_cfg["num_timesteps"],
        beta_start=diff_cfg["beta_start"],
        beta_end=diff_cfg["beta_end"],
        device=str(device),
    )
    model = TinyUNet(**config["model"]).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )

    # ---- 2. 数据 ------------------------------------------------------------
    dataset, loader = build_train_loader(
        data_dir=resolve_path(config["data_dir"]),
        batch_size=train_cfg["batch_size"],
        num_workers=train_cfg["num_workers"],
    )
    steps_per_epoch = len(loader)
    epochs = train_cfg["epochs"]
    total_steps = steps_per_epoch * epochs
    grad_clip_norm = float(train_cfg["grad_clip_norm"])
    log_every = int(train_cfg["log_every"])

    print(
        f"device={device} | GPU={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'N/A'} | "
        f"params={n_params:,} | train={len(dataset)} images | "
        f"{steps_per_epoch} steps/epoch × {epochs} epochs = {total_steps} steps",
        flush=True,
    )

    # ---- 3. 训练循环 ----------------------------------------------------------
    history: List[Tuple[int, int, float]] = []   # (step, epoch, loss)
    snapshots: Dict[int, np.ndarray] = {}        # epoch -> (8, 28, 28) 固定噪声采样快照
    global_step = 0
    t_start = time.perf_counter()

    csv_path = out_dir / "loss.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", "loss"])

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss_sum = 0.0

            for x_0, _ in loader:                      # 标签 y 在无条件 DDPM 里用不到
                x_0 = x_0.to(device, non_blocking=True)
                batch_size = x_0.shape[0]

                # ① 为 batch 里每个样本独立采样时间步 t ~ Uniform{0, ..., T-1}
                t = torch.randint(0, diffusion.num_timesteps, (batch_size,), device=device)

                # ② 采样标准高斯噪声 ε ~ N(0, I)
                epsilon = torch.randn_like(x_0)

                # ③ 前向加噪一步到位：x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
                x_t = diffusion.q_sample(x_0, t, epsilon)

                # ④ 噪声预测网络：输入 (x_t, t)，输出预测噪声 ε_θ(x_t, t)
                epsilon_theta = model(x_t, t)

                # ⑤ 损失：预测噪声与真实噪声的均方误差（对 batch、通道、像素取平均）
                loss = F.mse_loss(epsilon_theta, epsilon)

                # ⑥ 反向传播、梯度裁剪、更新参数
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

                # ⑦ 记录本步损失
                global_step += 1
                loss_value = float(loss.item())
                history.append((global_step, epoch, loss_value))
                writer.writerow([global_step, epoch, f"{loss_value:.6f}"])
                epoch_loss_sum += loss_value

                if global_step == 1 or global_step % log_every == 0:
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"epoch {epoch:2d}/{epochs} | step {global_step:5d}/{total_steps} | "
                        f"loss {loss_value:.4f} | {global_step / elapsed:.1f} step/s | {elapsed:.0f}s",
                        flush=True,
                    )

            # ---- 每个 epoch 结束：用固定噪声种子采样，记录生成质量的变化 ----------
            model.eval()
            snap_imgs, _ = diffusion.p_sample_loop(
                model,
                (int(sample_cfg["snapshot_samples"]), 1, 28, 28),
                seed=int(sample_cfg["snapshot_seed"]),
            )
            snapshots[epoch] = to_display(snap_imgs)
            print(
                f"  [epoch {epoch:2d} 结束] 平均损失 {epoch_loss_sum / steps_per_epoch:.4f} | "
                f"已完成 {global_step}/{total_steps} 步，用时 {time.perf_counter() - t_start:.0f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t_start

    # ---- 4. 保存 checkpoint、曲线、训练快照与指标 ------------------------------
    ckpt_path = out_dir / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "epoch": epochs,
            "global_step": global_step,
        },
        ckpt_path,
    )

    steps = np.array([h[0] for h in history])
    losses = np.array([h[2] for h in history])
    first_window = max(1, min(20, len(losses) // 10))
    last_window = max(1, min(100, len(losses) // 10))
    initial_loss = float(losses[:first_window].mean())
    final_loss = float(losses[-last_window:].mean())
    min_loss = float(losses.min())
    min_loss_step = int(steps[int(losses.argmin())])
    epoch_means = [
        float(np.mean([loss for _, ep, loss in history if ep == e])) for e in range(1, epochs + 1)
    ]

    plot_loss_curve(
        steps,
        losses,
        out_dir / "loss_curve.png",
        first_window=first_window,
        last_window=last_window,
        smooth_window=50,
    )
    plot_training_progress(
        snapshots,
        out_dir / "training_progress.png",
        cols=6,
        max_rows=8,
        steps_per_epoch=steps_per_epoch,
    )

    metrics: Dict[str, Any] = {
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        },
        "model": {
            "name": "TinyUNet",
            "params_total": n_params,
            "base_channels": config["model"]["base_channels"],
            "time_dim": config["model"]["time_dim"],
        },
        "data": {
            "name": "MNIST",
            "train_size": len(dataset),
            "batch_size": train_cfg["batch_size"],
            "steps_per_epoch": steps_per_epoch,
        },
        "training": {
            "epochs": epochs,
            "global_steps": global_step,
            "elapsed_sec": round(elapsed, 2),
            "sec_per_step": round(elapsed / global_step, 4),
            "optimizer": "AdamW",
            "learning_rate": train_cfg["learning_rate"],
            "weight_decay": train_cfg["weight_decay"],
            "grad_clip_norm": grad_clip_norm,
        },
        "loss": {
            "initial_mean": initial_loss,
            "initial_window_steps": first_window,
            "final_mean": final_loss,
            "final_window_steps": last_window,
            "min_step_loss": min_loss,
            "min_step_loss_at_step": min_loss_step,
            "drop_percent": round((initial_loss - final_loss) / initial_loss * 100.0, 2),
            "final_step_loss": float(losses[-1]),
            "epoch_means": epoch_means,
        },
    }
    save_json(metrics, out_dir / "train_metrics.json")

    print("\n===== 训练完成 =====")
    print(f"checkpoint : {ckpt_path}")
    print(f"总步数     : {global_step} | 用时 {elapsed:.1f}s | {elapsed / global_step * 1000:.1f} ms/step")
    print(f"初始损失   : 前 {first_window} 步平均 {initial_loss:.4f}")
    print(f"最终损失   : 后 {last_window} 步平均 {final_loss:.4f}（下降 {metrics['loss']['drop_percent']:.1f}%）")
    print(f"最低单步   : {min_loss:.4f} @ step {min_loss_step}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="训练一个轻量 DDPM（MNIST）")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.json"))
    parser.add_argument("--device", default=None, help="auto / cuda / cpu；默认读取配置")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config["seed"]))
    device = resolve_device(args.device or config.get("device", "auto"))
    train(config, device)


if __name__ == "__main__":
    main()
