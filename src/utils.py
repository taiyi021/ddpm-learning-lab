"""通用小工具：随机种子、设备选择、JSON 读写、配置读取。"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

# 仓库根目录（src/ 的上一级），保证从任何工作目录运行都能找到相对路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    """同时固定 Python、NumPy、PyTorch（CPU 与 CUDA）的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preferred: str = "auto") -> torch.device:
    """device 配置："auto" 时有 CUDA 用 CUDA，否则用 CPU。"""
    if preferred == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preferred)


def load_config(path: str | Path) -> Dict[str, Any]:
    """读取 JSON 配置文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Dict[str, Any], path: str | Path) -> None:
    """以 UTF-8、缩进 2 的格式保存 JSON（不转义中文）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_path(path: str | Path) -> Path:
    """相对路径按仓库根目录解析；绝对路径原样返回。"""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
