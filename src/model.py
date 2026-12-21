"""轻量时间条件 U-Net：输入 (x_t, t)，输出预测噪声 ε_θ(x_t, t)。

为什么用 U-Net 而不是简单 MLP？
- 图片去噪是“像素到像素”的任务，卷积的局部连接 + 权重共享很合适；
- U-Net 的下采样路径扩大感受野（看到整体形状），上采样路径恢复细节（笔画边缘）；
- 跳跃连接把浅层的高分辨率特征直接送给深层，MNIST 28×28 只需要 2 次下采样。

结构（默认 base_channels = 48，time_dim = 192，总计约 2.3M 参数）：

    x_t (1, 28, 28)
      └─ stem 3×3 卷积 ─────────────────────────────── 28×28, 48
          └─ ResBlock(48 → 48) ─────────────────────── skip1 (28×28, 48)
              └─ 步长 2 卷积 ────────────────────────── 14×14, 48
                  └─ ResBlock(48 → 96) ─────────────── skip2 (14×14, 96)
                      └─ 步长 2 卷积 ────────────────── 7×7, 96
                          ├─ ResBlock(96 → 192) ──┐
                          └─ ResBlock(192 → 192) ─┘ 瓶颈 (7×7, 192)
                      ┌─ 最近邻上采样 + 卷积 ────── 14×14, 96
                      │   与 skip2 拼接 → ResBlock(192 → 96)
              ┌─ 最近邻上采样 + 卷积 ────────────────── 28×28, 48
              │   与 skip1 拼接 → ResBlock(96 → 48)
      └─ GroupNorm + SiLU + 3×3 卷积 → ε_θ (1, 28, 28)

每个 ResBlock 都会把时间嵌入 time_emb 通过一个线性层投影后加到特征图上，
这样同一张 x_t 在不同 t 下会得到不同的去噪结果。
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """整数时间步 t → 正弦位置编码 → 两层 MLP。

    位置编码（d = dim，i = 0, ..., d/2 - 1）：
        PE(t, 2i)   = sin(t / 10000^(2i/d))
        PE(t, 2i+1) = cos(t / 10000^(2i/d))
    不同频率的正弦/余弦让网络能区分相邻的 t（例如 317 和 318），
    而不是只得到一个“大概多大”的标量。
    """

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0, "时间嵌入维度必须是偶数"
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        """t: (B,) 整数时间步下标 → 返回 (B, dim) 的时间嵌入。"""
        half = self.dim // 2
        # freqs[i] = 10000^(-2i/dim)，i = 0, ..., half-1
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        angles = t.float()[:, None] * freqs[None, :]                    # (B, half)
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, dim)
        return self.mlp(embedding)


class ResBlock(nn.Module):
    """带时间条件注入的残差块。

        h = Conv1(SiLU(Norm1(x)))
        h = h + TimeProj(time_emb)          # 按通道广播到每个像素
        h = Conv2(SiLU(Norm2(h)))
        out = h + Skip(x)                   # 通道数不同时 Skip 是 1×1 卷积

    GroupNorm 不依赖 batch 统计量，小 batch 也稳定；SiLU 是平滑版 ReLU。
    """

    def __init__(self, in_channels: int, out_channels: int, time_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_channels))
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor, time_emb: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(time_emb)[:, :, None, None]   # (B, C) → (B, C, 1, 1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class TinyUNet(nn.Module):
    """面向 28×28 灰度图的轻量 U-Net 噪声预测网络。"""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 48,
        time_dim: Optional[int] = None,
    ):
        super().__init__()
        time_dim = time_dim if time_dim is not None else base_channels * 4
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        # 时间步编码器
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)

        # 编码器（下采样路径）
        self.stem = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)          # 28×28, c1
        self.down1 = ResBlock(c1, c1, time_dim)                                   # 28×28, c1（skip1）
        self.downsample1 = nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1)  # 14×14, c1
        self.down2 = ResBlock(c1, c2, time_dim)                                   # 14×14, c2（skip2）
        self.downsample2 = nn.Conv2d(c2, c2, kernel_size=3, stride=2, padding=1)  # 7×7, c2

        # 瓶颈
        self.mid1 = ResBlock(c2, c3, time_dim)                                    # 7×7, c3
        self.mid2 = ResBlock(c3, c3, time_dim)                                    # 7×7, c3

        # 解码器（上采样路径）
        self.upsample1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c3, c2, kernel_size=3, padding=1),
        )                                                                         # 14×14, c2
        self.up1 = ResBlock(c2 + c2, c2, time_dim)                                # 14×14, c2
        self.upsample2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1),
        )                                                                         # 28×28, c1
        self.up2 = ResBlock(c1 + c1, c1, time_dim)                                # 28×28, c1

        # 输出头：预测每个像素的噪声 ε_θ，通道数等于输入通道数
        self.out_norm = nn.GroupNorm(8, c1)
        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1)

    def forward(self, x_t: Tensor, t: Tensor) -> Tensor:
        """x_t: (B, 1, 28, 28)；t: (B,) long → 返回 ε_θ，形状 (B, 1, 28, 28)。"""
        emb = self.time_embedding(t)                       # (B, time_dim)

        h1 = self.down1(self.stem(x_t), emb)               # 28×28, c1（留给跳跃连接）
        h = self.downsample1(h1)                           # 14×14, c1
        h2 = self.down2(h, emb)                            # 14×14, c2（留给跳跃连接）
        h = self.downsample2(h2)                           # 7×7, c2

        h = self.mid1(h, emb)
        h = self.mid2(h, emb)

        h = self.upsample1(h)                              # 14×14, c2
        h = self.up1(torch.cat([h, h2], dim=1), emb)       # 拼接 skip2 → 14×14, c2
        h = self.upsample2(h)                              # 28×28, c1
        h = self.up2(torch.cat([h, h1], dim=1), emb)       # 拼接 skip1 → 28×28, c1

        return self.out_conv(F.silu(self.out_norm(h)))


def count_parameters(model: nn.Module) -> int:
    """统计可训练参数个数。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 最简自检：输入输出形状一致
    net = TinyUNet(base_channels=48, time_dim=192)
    dummy_x = torch.randn(2, 1, 28, 28)
    dummy_t = torch.tensor([0, 999])
    out = net(dummy_x, dummy_t)
    print("output shape:", tuple(out.shape), "| trainable params:", count_parameters(net))
