#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Day 4 闭卷默写练习：补全 5 个 TODO，让训练循环与采样循环跑通。

用法（填完后）：
  python day4_fill_in.py --steps 20 --n 4
它与 day4_minimal.py 的区别：这里挖掉 5 处核心公式/步骤，其余脚手架（模型、数据、保存图片）已经给好。
"""
import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from src.model import SmallUNet

DATA_ROOT = ROOT.parent / "ddpm_handbook" / "data"


def make_schedule(T=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
    betas = torch.linspace(beta_start, beta_end, T, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cumprod


# ---------------------------------------------------------------------------
# TODO 1：前向闭式 q(x_t | x_0)
# ---------------------------------------------------------------------------
def q_sample(x0, t_idx, alphas_cumprod, noise):
    ab = alphas_cumprod[t_idx].view(-1, 1, 1, 1)
    # 提示：x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε
    xt = None
    if xt is None:
        raise NotImplementedError("TODO 1：写出 x_t = sqrt(ab) * x0 + sqrt(1 - ab) * noise")
    return xt


def train_loop(model, loader, opt, alphas_cumprod, T, steps, device):
    model.train()
    it = iter(loader)
    last = None
    for step in range(1, steps + 1):
        try:
            x0, _ = next(it)
        except StopIteration:
            it = iter(loader)
            x0, _ = next(it)
        x0 = x0.to(device)

        t_idx = torch.randint(0, T, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)
        xt = q_sample(x0, t_idx, alphas_cumprod, noise)

        pred = model(xt, t_idx)

        # TODO 2：噪声预测的训练损失（预测值 pred vs 真实噪声 noise）
        loss = None
        if loss is None:
            raise NotImplementedError("TODO 2：loss = F.mse_loss(pred, noise)")

        # TODO 3：反向传播三步（清梯度 → 反传 → 更新）
        if step == 1:
            raise NotImplementedError("TODO 3：opt.zero_grad(); loss.backward(); opt.step()")

        last = loss.item()
        if step == 1 or step % 10 == 0 or step == steps:
            print(f"step {step:3d} | loss {last:.4f}")
    return last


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

        # TODO 4：由 x_t 与 ε_θ 计算后验均值 μ_θ（ε 形式）
        # 提示：μ_θ = (x_t - β_t / √(1-ᾱ_t) * ε_θ) / √α_t
        mean = None
        if mean is None:
            raise NotImplementedError("TODO 4：写出 mean = (x - beta_t/sqrt(1-ab_t)*eps) / sqrt(alpha_t)")

        # TODO 5：t > 1 时加 √β_t z；t == 1 时直接 x = mean（不加噪声）
        if t > 1:
            raise NotImplementedError("TODO 5：z = torch.randn(...); x = mean + torch.sqrt(beta_t) * z")
        else:
            x = None
            if x is None:
                raise NotImplementedError("TODO 5：t == 1 时 x = mean")
    return x.clamp(-1.0, 1.0)


def save_grid(samples, path, tile=96, pad=4):
    n = samples.shape[0]
    side = int(round(math.sqrt(n)))
    arr = ((samples.cpu().float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).squeeze(1).numpy()
    W = side * tile + (side + 1) * pad
    grid = Image.new("L", (W, W), color=255)
    for i in range(n):
        r, c = divmod(i, side)
        grid.paste(Image.fromarray(arr[i]).resize((tile, tile), Image.NEAREST),
                   (pad + c * (tile + pad), pad + r * (tile + pad)))
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(HERE / "out" / "fill_in_samples.png"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    betas, alphas, abar = make_schedule(T=args.T, device=device)
    model = SmallUNet(T=args.T).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    ds = datasets.MNIST(root=str(DATA_ROOT), train=True, download=False, transform=tfm)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)

    last = train_loop(model, loader, opt, abar, args.T, args.steps, device)
    samples = sample_loop(model, betas, alphas, abar, args.n, args.seed, device)
    save_grid(samples, Path(args.out))
    print(f"OK | last loss {last:.4f} | samples {tuple(samples.shape)} -> {args.out}")


if __name__ == "__main__":
    main()
