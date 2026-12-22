"""轻量时间条件 U-Net（TinyUNet）：输入 (x_t, t)，输出预测目标（默认噪声 ε_θ）。

核心/外围标记
-------------
【核心必看：需理解并能自己敲出】
    SinusoidalTimeEmbedding.forward   把整数 t 变成正弦/余弦时间嵌入
    ResBlock.forward                  时间嵌入如何注入每个残差块
    TinyUNet.forward                  编码器 → 瓶颈 → 解码器（跳跃连接）→ 输出头
【外围工程：AI生成，了解调用接口即可】
    ResBlock.__init__ / TinyUNet.__init__ 的模块搭建、build_model、count_parameters

消融开关（configs/experiments.json → model 段）
-----------------------------------------------
use_time_embedding : True（默认）| False（消融①：t 完全不进入网络，去掉时间嵌入与 time_proj）
prediction_type    : "epsilon"（默认，网络输出 ε_θ）| "x0"（消融⑤：网络输出 x̂_0）
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


# =====================================================================
# 【核心必看：需理解并能自己敲出】 正弦时间步嵌入
# =====================================================================
class SinusoidalTimeEmbedding(nn.Module):
    """整数时间步 t → 正弦位置编码 → 两层 MLP。

        PE(t, 2i)   = sin(t / 10000^(2i/d))
        PE(t, 2i+1) = cos(t / 10000^(2i/d)),   i = 0, ..., d/2 - 1
        time_emb(t) = MLP(PE(t)) ∈ R^d
    """

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0, "时间嵌入维度必须是偶数"
        self.dim = dim
        # 【外围工程】两层 MLP 的结构搭建
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        """t: (B,) 整数时间步下标 → 返回 (B, dim) 的时间嵌入。"""
        # ---- 【核心必看：需理解并能自己敲出】 ---------------------------------
        half = self.dim // 2
        # freqs[i] = 10000^(-2i/dim) = exp(-ln(10000) · i / half)
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        angles = t.float()[:, None] * freqs[None, :]                    # (B, half)
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, dim)
        return self.mlp(embedding)
        # ------------------------------------------------------------------ end


# =====================================================================
# 【核心必看：需理解并能自己敲出】 残差块：时间嵌入的注入方式
# =====================================================================
class ResBlock(nn.Module):
    """带时间条件注入的残差块。

        h = Conv1(SiLU(Norm1(x)))
        h = h + TimeProj(time_emb)        # (B, C) → (B, C, 1, 1)，按通道广播到每个像素
        h = Conv2(SiLU(Norm2(h)))
        out = h + Skip(x)                 # 通道数不同时 Skip 为 1×1 卷积

    use_time_embedding=False 时不创建 time_proj，forward 里忽略 time_emb（消融①）。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        groups: int = 8,
        use_time_embedding: bool = True,
    ):
        super().__init__()
        # 【外围工程】模块搭建：GroupNorm + 3×3 卷积 + 时间投影 + 残差 1×1 卷积
        self.use_time_embedding = use_time_embedding
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = (
            nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_channels))
            if use_time_embedding
            else None
        )
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor, time_emb: Optional[Tensor] = None) -> Tensor:
        # ---- 【核心必看：需理解并能自己敲出】 ---------------------------------
        h = self.conv1(F.silu(self.norm1(x)))
        if self.time_proj is not None:                       # 是否注入时间条件
            h = h + self.time_proj(time_emb)[:, :, None, None]   # (B, C) → (B, C, 1, 1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)
        # ------------------------------------------------------------------ end


# =====================================================================
# 【核心必看：需理解并能自己敲出】 TinyUNet 前向计算
# =====================================================================
class TinyUNet(nn.Module):
    """面向 28×28 灰度图的轻量 U-Net 噪声预测网络。"""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 48,
        time_dim: Optional[int] = None,
        use_time_embedding: bool = True,
    ):
        super().__init__()
        time_dim = time_dim if time_dim is not None else base_channels * 4
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.use_time_embedding = use_time_embedding

        # 【外围工程】时间编码器 + 编码器/瓶颈/解码器的模块搭建
        self.time_embedding = SinusoidalTimeEmbedding(time_dim) if use_time_embedding else None

        self.stem = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)          # 28×28, c1
        self.down1 = ResBlock(c1, c1, time_dim, use_time_embedding=use_time_embedding)  # skip1
        self.downsample1 = nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1)  # → 14×14
        self.down2 = ResBlock(c1, c2, time_dim, use_time_embedding=use_time_embedding)  # skip2
        self.downsample2 = nn.Conv2d(c2, c2, kernel_size=3, stride=2, padding=1)  # → 7×7

        self.mid1 = ResBlock(c2, c3, time_dim, use_time_embedding=use_time_embedding)
        self.mid2 = ResBlock(c3, c3, time_dim, use_time_embedding=use_time_embedding)

        self.upsample1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c3, c2, kernel_size=3, padding=1),
        )                                                                         # → 14×14
        self.up1 = ResBlock(c2 + c2, c2, time_dim, use_time_embedding=use_time_embedding)
        self.upsample2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1),
        )                                                                         # → 28×28
        self.up2 = ResBlock(c1 + c1, c1, time_dim, use_time_embedding=use_time_embedding)

        self.out_norm = nn.GroupNorm(8, c1)
        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1)

    def forward(self, x_t: Tensor, t: Tensor) -> Tensor:
        """x_t: (B, 1, 28, 28)；t: (B,) long → 输出与 x_t 同形状的预测（ε_θ 或 x̂_0）。"""
        # ---- 【核心必看：需理解并能自己敲出】 ---------------------------------
        # 0) 时间步嵌入（去掉时间条件时直接跳过，t 不参与任何计算）
        time_emb = self.time_embedding(t) if self.time_embedding is not None else None

        # 1) 编码器：分辨率 28 → 14 → 7，通道 48 → 96 → 192；h1、h2 留给跳跃连接
        h1 = self.down1(self.stem(x_t), time_emb)          # 28×28, 48
        h = self.downsample1(h1)                           # 14×14, 48
        h2 = self.down2(h, time_emb)                       # 14×14, 96
        h = self.downsample2(h2)                           # 7×7, 96

        # 2) 瓶颈
        h = self.mid1(h, time_emb)                         # 7×7, 192
        h = self.mid2(h, time_emb)                         # 7×7, 192

        # 3) 解码器：上采样 + 拼接跳跃特征 + ResBlock
        h = self.upsample1(h)                              # 14×14, 96
        h = self.up1(torch.cat([h, h2], dim=1), time_emb)  # 192 → 96
        h = self.upsample2(h)                              # 28×28, 48
        h = self.up2(torch.cat([h, h1], dim=1), time_emb)  # 96 → 48

        # 4) 输出头：逐像素输出 1 个通道
        return self.out_conv(F.silu(self.out_norm(h)))
        # ------------------------------------------------------------------ end


# =====================================================================
# 【外围工程：AI生成，了解调用接口即可】
# =====================================================================
def build_model(model_cfg: Dict[str, Any]) -> TinyUNet:
    """根据配置字典构造 TinyUNet（忽略 prediction_type 等非结构字段）。"""
    return TinyUNet(
        in_channels=int(model_cfg.get("in_channels", 1)),
        out_channels=int(model_cfg.get("out_channels", 1)),
        base_channels=int(model_cfg.get("base_channels", 48)),
        time_dim=model_cfg.get("time_dim", None),
        use_time_embedding=bool(model_cfg.get("use_time_embedding", True)),
    )


def count_parameters(model: nn.Module) -> int:
    """统计可训练参数个数。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 最简自检：有/无时间嵌入两种模式的输出形状与参数量
    for flag in (True, False):
        net = TinyUNet(base_channels=48, time_dim=192, use_time_embedding=flag)
        y = net(torch.randn(2, 1, 28, 28), torch.tensor([0, 999]))
        print(f"use_time_embedding={flag}: output {tuple(y.shape)}, params={count_parameters(net):,}")
