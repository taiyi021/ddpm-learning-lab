#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Day 4 最小可运行 DDPM：只保留两个核心循环 —— 训练循环与采样循环。

对应公式（论文 t = 1..T；代码里 t_idx = t - 1）：
  前向闭式    q(x_t|x_0) = N(√ᾱ_t x_0, (1-ᾱ_t) I)
              x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε,   ε ~ N(0, I)
  训练目标    L = E_{t,x_0,ε} || ε - ε_θ(x_t, t) ||²
  反向一步    μ_θ(x_t, t) = 1/√α_t · (x_t - β_t/√(1-ᾱ_t) · ε_θ(x_t, t))
              x_{t-1} = μ_θ + √β_t z (t > 1),  x_0 = μ_θ (t = 1)
用法：
  python day4_minimal.py train  --steps 400
  python day4_minimal.py sample --ckpt out/day4_ckpt.pt --n 16
  python day4_minimal.py sample --ckpt ../experiments/baseline_linear_eps_ema/ckpt_last.pt --n 16
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from src.model import SmallUNet  # 第 3 天内容：U-Net 结构直接复用

DATA_ROOT = ROOT.parent / "ddpm_handbook" / "data"
OUT_DIR = HERE / "out"


# ----------------------------------------------------------------------------
# 0. β schedule：linear，T = 1000，β: 1e-4 → 0.02
#    α_t = 1 - β_t,  ᾱ_t = ∏_{s<=t} α_s
# ----------------------------------------------------------------------------
def make_schedule(T=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
    betas = torch.linspace(beta_start, beta_end, T, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cumprod


def q_sample(x0, t_idx, alphas_cumprod, noise):
    """前向闭式：x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε（任意 t 一步到位，不递归）。"""
    ab = alphas_cumprod[t_idx].view(-1, 1, 1, 1)
    return torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise


# ----------------------------------------------------------------------------
# 1. 训练循环（8 行核心）
# ----------------------------------------------------------------------------
def train_loop(model, loader, opt, alphas_cumprod, T, steps, device, log_every=25):
    model.train()
    it = iter(loader)
    last = None
    for step in range(1, steps + 1):
        # ① 取一批干净图 x_0
        try:
            x0, _ = next(it)
        except StopIteration:
            it = iter(loader)
            x0, _ = next(it)
        x0 = x0.to(device)

        # ② 随机时间步 t ~ U{0..T-1}，噪声 ε ~ N(0, I)
        t_idx = torch.randint(0, T, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)

        # ③ 前向加噪（闭式）：x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε
        xt = q_sample(x0, t_idx, alphas_cumprod, noise)

        # ④ 网络预测噪声 + 噪声 MSE
        pred = model(xt, t_idx)
        loss = F.mse_loss(pred, noise)

        # ⑤ 反向传播与更新
        opt.zero_grad()
        loss.backward()
        opt.step()

        last = loss.item()
        if step == 1 or step % log_every == 0 or step == steps:
            print(f"step {step:4d} | loss {last:.4f}", flush=True)
    return last


# ----------------------------------------------------------------------------
# 2. 采样循环（6 行核心）：从 x_T ~ N(0, I) 倒序走到 x_0
# ----------------------------------------------------------------------------
@torch.no_grad()
def sample_loop(model, betas, alphas, alphas_cumprod, n, seed, device, shape=(1, 28, 28)):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(n, *shape, device=device, generator=gen)  # x_T ~ N(0, I)
    T = betas.shape[0]
    for t in range(T, 0, -1):
        t_idx = torch.full((n,), t - 1, device=device, dtype=torch.long)
        eps = model(x, t_idx)
        beta_t = betas[t - 1]
        alpha_t = alphas[t - 1]
        ab_t = alphas_cumprod[t - 1]

        # 后验均值（ε 形式）：μ_θ = 1/√α_t · (x_t - β_t/√(1-ᾱ_t) · ε_θ)
        mean = (x - beta_t / torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(alpha_t)
        if t > 1:
            z = torch.randn(x.shape, device=device, generator=gen)
            x = mean + torch.sqrt(beta_t) * z
        else:
            x = mean  # 最后一步 t=1 不加噪声，直接输出 x_0
    return x.clamp(-1.0, 1.0)


def save_grid(samples, path, tile=96, pad=4):
    n = samples.shape[0]
    side = int(round(math.sqrt(n)))
    arr = ((samples.cpu().float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).squeeze(1).numpy()
    W = side * tile + (side + 1) * pad
    grid = Image.new("L", (W, W), color=255)
    for i in range(n):
        r, c = divmod(i, side)
        tile_img = Image.fromarray(arr[i]).resize((tile, tile), Image.NEAREST)
        grid.paste(tile_img, (pad + c * (tile + pad), pad + r * (tile + pad)))
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--steps", type=int, default=400)
    tr.add_argument("--batch", type=int, default=128)
    tr.add_argument("--T", type=int, default=1000)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--out", default=str(OUT_DIR / "day4_ckpt.pt"))

    sp = sub.add_parser("sample")
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--n", type=int, default=16)
    sp.add_argument("--T", type=int, default=1000)
    sp.add_argument("--seed", type=int, default=123)
    sp.add_argument("--out", default=str(OUT_DIR / "day4_samples.png"))

    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    if args.mode == "train":
        betas, alphas, abar = make_schedule(T=args.T, device=device)
        model = SmallUNet(T=args.T).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
        ds = datasets.MNIST(root=str(DATA_ROOT), train=True, download=False, transform=tfm)
        loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
        t0 = time.perf_counter()
        last = train_loop(model, loader, opt, abar, args.T, args.steps, device)
        elapsed = time.perf_counter() - t0
        ckpt_path = Path(args.out)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "config": {"T": args.T, "base_channels": model.base_channels,
                       "time_emb_dim": 128, "groups": 8},
            "loss_last": last, "steps": args.steps,
        }, ckpt_path)
        print(f"saved {ckpt_path} | {elapsed:.1f}s | {elapsed / args.steps * 1000:.1f} ms/step")

    else:
        ckpt = torch.load(args.ckpt, map_location=device)
        cfg = ckpt.get("config") or {}
        T = int(cfg.get("T", args.T))
        betas, alphas, abar = make_schedule(T=T, device=device)
        model = SmallUNet(T=T, base_channels=cfg.get("base_channels", 32),
                          time_emb_dim=cfg.get("time_emb_dim", 128),
                          groups=cfg.get("groups", 8)).to(device)
        model.load_state_dict(ckpt["model"])
        t0 = time.perf_counter()
        samples = sample_loop(model, betas, alphas, abar, args.n, args.seed, device)
        elapsed = time.perf_counter() - t0
        save_grid(samples, Path(args.out))
        info = {
            "mode": "sample", "checkpoint": str(args.ckpt), "T": T, "n": args.n,
            "seed": args.seed, "elapsed_sec": round(elapsed, 2),
            "sample_mean": round(float(samples.mean()), 4),
            "sample_std": round(float(samples.std()), 4),
            "out": str(args.out),
        }
        print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
