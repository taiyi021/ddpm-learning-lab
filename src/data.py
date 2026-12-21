"""MNIST 数据加载：把像素从 [0, 1] 归一化到 [-1, 1]，与 N(0, I) 噪声的尺度匹配。"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


def mnist_transform() -> transforms.Compose:
    """PIL 图片 → (1, 28, 28) 浮点张量，数值范围 [-1, 1]。"""
    return transforms.Compose(
        [
            transforms.ToTensor(),                       # [0, 255] → [0, 1]，形状 (1, 28, 28)
            transforms.Lambda(lambda x: x * 2.0 - 1.0),  # [0, 1] → [-1, 1]
        ]
    )


def build_train_loader(
    data_dir: Path,
    batch_size: int,
    num_workers: int = 0,
    download: bool = True,
) -> Tuple[Dataset, DataLoader]:
    """构建训练集与 DataLoader（打乱、丢弃最后一个不完整 batch）。"""
    dataset = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=download,
        transform=mnist_transform(),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader


def load_image_batch(
    data_dir: Path,
    num_images: int,
    train: bool = False,
    start: int = 0,
    download: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """按顺序取 [start, start + num_images) 的图片，返回 (图片 (N,1,28,28), 标签 (N,))。

    用于固定参照图（前向加噪示意）和固定评估集（按时间步统计损失）。
    """
    dataset = datasets.MNIST(
        root=str(data_dir),
        train=train,
        download=download,
        transform=mnist_transform(),
    )
    images = [dataset[start + i][0] for i in range(num_images)]
    labels = [int(dataset[start + i][1]) for i in range(num_images)]
    return torch.stack(images, dim=0), torch.tensor(labels, dtype=torch.long)
