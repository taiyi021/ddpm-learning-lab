"""DDPM 训练循环（MNIST）。

用法（在 PyCharm 里可直接右键 Run；或终端执行）：
    python -m src.train --config baseline
    python -m src.train --config baseline_8ep
    python src/train.py --config baseline

训练目标（DDPM 论文的简化损失）：
    L_simple(θ) = E_{t ~ U{0..T-1}, x_0, ε ~ N(0,I)} [ ‖ε − ε_θ(x_t, t)‖² ]
        其中 x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε
    消融⑤（预测 x0）时把目标换成 x_0：L = E[ ‖x_0 − x̂_θ(x_t, t)‖² ]，其余步骤不变。
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# 让“右键直接运行 src/train.py”和“python -m src.train”都能找到 src 包
if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_experiment_config
from src.data import build_train_loader
from src.diffusion import GaussianDiffusion
from src.model import build_model, count_parameters
from src.utils import (
    ensure_dir,
    load_config,
    resolve_device,
    resolve_path,
    save_json,
    set_seed,
)
from src.visualize import plot_loss_curve, plot_training_progress, to_display


def train_experiment(config: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """完整训练流程：数据 → 模型 → 训练循环 → 保存 checkpoint / 曲线 / 指标。"""
    # ==================================================================
    # 【外围工程：AI生成，了解调用接口即可】 目录、随机种子、日志、配置
    # ==================================================================
    out_dir = ensure_dir(resolve_path(config["output_dir"]))
    diff_cfg = config["diffusion"]
    train_cfg = config["train"]
    sample_cfg = config["sample"]
    model_cfg = config["model"]
    prediction_type = model_cfg.get("prediction_type", "epsilon")
    save_snapshots = bool(train_cfg.get("save_snapshots", True))
    verbose = bool(train_cfg.get("verbose", True))

    # ---- 1. 扩散调度表 + 预测网络 + 优化器 ---------------------------------
    diffusion = GaussianDiffusion(
        num_timesteps=diff_cfg["num_timesteps"],
        schedule=diff_cfg.get("schedule", "linear"),
        beta_start=diff_cfg["beta_start"],
        beta_end=diff_cfg["beta_end"],
        cosine_s=diff_cfg.get("cosine_s", 0.008),
        device=str(device),
    )
    model = build_model(model_cfg).to(device)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )

    # ---- 2. 数据 -----------------------------------------------------------
    dataset, loader = build_train_loader(
        data_dir=resolve_path(config["data_dir"]),
        batch_size=train_cfg["batch_size"],
        num_workers=train_cfg.get("num_workers", 0),
    )
    steps_per_epoch = len(loader)
    epochs = int(train_cfg["epochs"])
    total_steps = steps_per_epoch * epochs
    grad_clip_norm = float(train_cfg["grad_clip_norm"])
    log_every = int(train_cfg.get("log_every", 50))

    if verbose:
        print(
            f"[{config.get('name', 'baseline')}] device={device} | "
            f"GPU={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} | "
            f"params={n_params:,} | schedule={diffusion.schedule} | target={prediction_type} | "
            f"time_emb={model_cfg.get('use_time_embedding', True)}",
            flush=True,
        )
        print(
            f"  train={len(dataset)} images | {steps_per_epoch} steps/epoch × {epochs} epochs "
            f"= {total_steps} steps",
            flush=True,
        )

    # ==================================================================
    # 【核心必看：需理解并能自己敲出】 训练循环核心（① ~ ⑦）
    # ==================================================================
    history: List[Tuple[int, int, float]] = []   # (step, epoch, loss)
    snapshots: Dict[int, np.ndarray] = {}
    global_step = 0
    t_start = time.perf_counter()

    csv_path = out_dir / "loss.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", "loss"])

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss_sum = 0.0

            for x_0, _ in loader:                      # 标签 y 用不到，直接丢弃
                x_0 = x_0.to(device, non_blocking=True)  # (B, 1, 28, 28)，像素已归一化到 [-1, 1]
                batch_size = x_0.shape[0]

                # ① 为每个样本独立采样时间步 t ~ Uniform{0, ..., T-1}
                t = torch.randint(0, diffusion.num_timesteps, (batch_size,), device=device)
                # ② 采样标准高斯噪声 ε ~ N(0, I)
                epsilon = torch.randn_like(x_0)
                # ③ 前向加噪一步到位：x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
                x_t = diffusion.q_sample(x_0, t, epsilon)
                # ④ 噪声预测网络：输入 (x_t, t)，输出 ε_θ（x0 模式输出 x̂_0）
                model_out = model(x_t, t)
                # ⑤ 损失：默认拟合噪声 ε；消融⑤改成拟合干净图片 x_0
                target = epsilon if prediction_type == "epsilon" else x_0
                loss = F.mse_loss(model_out, target)
                # ⑥ 反向传播、梯度裁剪、更新参数
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
                # ⑦ 记录本步损失（写入 outputs/.../loss.csv）
                global_step += 1
                loss_value = float(loss.item())
                history.append((global_step, epoch, loss_value))
                writer.writerow([global_step, epoch, f"{loss_value:.6f}"])
                epoch_loss_sum += loss_value

                # ---- 以下为外围绕：日志打印 ---------------------------------
                if verbose and (global_step == 1 or global_step % log_every == 0):
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"epoch {epoch:2d}/{epochs} | step {global_step:5d}/{total_steps} | "
                        f"loss {loss_value:.4f} | {global_step / elapsed:.1f} step/s | {elapsed:.0f}s",
                        flush=True,
                    )

            # ---- 【外围工程】 每个 epoch 结束可选：固定噪声采样快照（基础实验用） ----
            if save_snapshots:
                model.eval()
                snap_imgs, _ = diffusion.p_sample_loop(
                    model,
                    (int(sample_cfg["snapshot_samples"]), 1, 28, 28),
                    seed=int(sample_cfg["snapshot_seed"]),
                    prediction_type=prediction_type,
                )
                snapshots[epoch] = to_display(snap_imgs)
                if verbose:
                    print(
                        f"  [epoch {epoch:2d} 结束] 平均损失 {epoch_loss_sum / steps_per_epoch:.4f} | "
                        f"已完成 {global_step}/{total_steps} 步，用时 {time.perf_counter() - t_start:.0f}s",
                        flush=True,
                    )

    elapsed = time.perf_counter() - t_start

    # ==================================================================
    # 【外围工程：AI生成，了解调用接口即可】 保存 checkpoint、绘图、指标
    # ==================================================================
    ckpt_path = out_dir / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "epoch": epochs,
            "global_step": global_step,
            "prediction_type": prediction_type,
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
        prediction_type=prediction_type,
        title=f"训练损失曲线（{config.get('label', config.get('name', 'baseline'))}）",
    )
    if snapshots:
        plot_training_progress(
            snapshots,
            out_dir / "training_progress.png",
            cols=6,
            max_rows=8,
            steps_per_epoch=steps_per_epoch,
        )

    metrics: Dict[str, Any] = {
        "experiment": config.get("name", "baseline"),
        "label": config.get("label", config.get("name", "baseline")),
        "prediction_type": prediction_type,
        "schedule": diffusion.schedule,
        "use_time_embedding": bool(model_cfg.get("use_time_embedding", True)),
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
            "base_channels": model_cfg["base_channels"],
            "time_dim": model_cfg["time_dim"],
            "use_time_embedding": bool(model_cfg.get("use_time_embedding", True)),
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
            "target": "epsilon" if prediction_type == "epsilon" else "x0",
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

    if verbose:
        print(f"\n===== [{config.get('name', 'baseline')}] 训练完成 =====", flush=True)
        print(f"checkpoint : {ckpt_path}")
        print(f"总步数     : {global_step} | 用时 {elapsed:.1f}s | {elapsed / global_step * 1000:.1f} ms/step")
        print(f"初始损失   : 前 {first_window} 步平均 {initial_loss:.4f}")
        print(f"最终损失   : 后 {last_window} 步平均 {final_loss:.4f}（下降 {metrics['loss']['drop_percent']:.1f}%）")
        print(f"最低单步   : {min_loss:.4f} @ step {min_loss_step}", flush=True)
    return metrics


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="训练一个轻量 DDPM（MNIST）")
    parser.add_argument("--config", default="baseline", help="实验名（baseline / baseline_8ep / ...）或 JSON 路径")
    parser.add_argument("--device", default=None, help="auto / cuda / cpu；默认读取配置")
    parser.add_argument("--epochs", type=int, default=None, help="可选：临时覆盖训练 epoch 数（调试用）")
    args = parser.parse_args(argv)

    config = get_experiment_config(args.config) if not str(args.config).endswith(".json") else load_config(args.config)
    if args.epochs is not None:
        config["train"]["epochs"] = int(args.epochs)
    set_seed(int(config["seed"]))
    device = resolve_device(args.device or config.get("device", "auto"))
    train_experiment(config, device)


if __name__ == "__main__":
    main()
