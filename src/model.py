"""Small U-Net for 28x28 grayscale images with discrete time embedding."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, time_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, cout)
        self.norm2 = nn.GroupNorm(groups, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class ResSeq(nn.Module):
    """Run a sequence of ResBlocks, each receiving the shared time embedding."""

    def __init__(self, *blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, temb):
        for block in self.blocks:
            x = block(x, temb)
        return x


class SmallUNet(nn.Module):
    """Two downsampling levels: 28 -> 14 -> 7 -> 14 -> 28.

    t_idx is a LongTensor [B] in [0, T-1]; time conditioning uses an embedding
    table of size T (fixed discrete time steps, as in Phase 1 config T=1000).
    """

    def __init__(self, T: int = 1000, base_channels: int = 32,
                 time_emb_dim: int = 128, groups: int = 8):
        super().__init__()
        b = base_channels
        self.base_channels = b
        self.T = T

        self.time_embedding = nn.Embedding(T, time_emb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.inc = nn.Conv2d(1, b, 3, padding=1)
        self.d1 = ResSeq(
            ResBlock(b, b, time_emb_dim, groups),
            ResBlock(b, b, time_emb_dim, groups),
        )
        self.down1 = nn.Conv2d(b, b, 3, stride=2, padding=1)

        self.d2 = ResSeq(
            ResBlock(b, b * 2, time_emb_dim, groups),
            ResBlock(b * 2, b * 2, time_emb_dim, groups),
        )
        self.down2 = nn.Conv2d(b * 2, b * 2, 3, stride=2, padding=1)

        self.mid1 = ResBlock(b * 2, b * 4, time_emb_dim, groups)
        self.mid2 = ResBlock(b * 4, b * 2, time_emb_dim, groups)

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.u1 = ResBlock(b * 4, b * 2, time_emb_dim, groups)
        self.u1b = ResBlock(b * 2, b * 2, time_emb_dim, groups)

        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.u2 = ResBlock(b * 3, b, time_emb_dim, groups)
        self.u2b = ResBlock(b, b, time_emb_dim, groups)

        self.out_norm = nn.GroupNorm(groups, b)
        self.out = nn.Conv2d(b, 1, 3, padding=1)

    def forward(self, x, t_idx):
        temb = self.time_mlp(self.time_embedding(t_idx))
        h1 = self.d1(self.inc(x), temb)
        h2 = self.d2(self.down1(h1), temb)
        h = self.mid1(self.down2(h2), temb)
        h = self.mid2(h, temb)
        h = self.u1b(self.u1(torch.cat([self.up1(h), h2], dim=1), temb), temb)
        h = self.u2b(self.u2(torch.cat([self.up2(h), h1], dim=1), temb), temb)
        return self.out(F.silu(self.out_norm(h)))
