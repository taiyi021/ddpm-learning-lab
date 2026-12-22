"""【外围工程：AI生成，了解调用接口即可】PyCharm 一键入口：基础实验 / 消融实验。

在 PyCharm 里打开本文件，修改下面这一行 RUN_TARGET，然后右键 Run 即可：
    RUN_TARGET = "baseline"   # 只跑基础实验：训练 16 epoch + 采样/绘图（RTX 3060 约 12 分钟）
    RUN_TARGET = "ablation"   # 只跑 5 组消融实验（已训练的实验会跳过，只采样+汇总）
    RUN_TARGET = "all"        # 先基础实验，再消融实验

也可以在终端指定（优先级高于 RUN_TARGET）：
    python main.py --target baseline
    python main.py --target ablation
    python -m src.ablation --only time_embedding      # 只跑某一组消融
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

# ================== 在 PyCharm 里只改这一行 ==================
RUN_TARGET = "all"  # 可选："baseline" / "ablation" / "all"
# ============================================================

from src.ablation import run_ablation
from src.config import get_experiment_config
from src.sample import run_sampling_pipeline
from src.train import train_experiment
from src.utils import resolve_device, set_seed


def run_baseline(device_str: str | None = None, epochs: int | None = None) -> None:
    """基础实验：训练 baseline（16 epoch）+ 生成基础图表。"""
    cfg = get_experiment_config("baseline")
    if epochs is not None:
        cfg["train"]["epochs"] = int(epochs)
    set_seed(int(cfg["seed"]))
    device = resolve_device(device_str or cfg.get("device", "auto"))
    train_experiment(cfg, device)
    run_sampling_pipeline(cfg, device)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="DDPM 一键入口：baseline / ablation / all")
    parser.add_argument("--target", default=None, choices=["baseline", "ablation", "all"], help="覆盖 RUN_TARGET")
    parser.add_argument("--device", default=None, help="auto / cuda / cpu")
    parser.add_argument("--epochs", type=int, default=None, help="仅 baseline：临时覆盖 epoch 数（调试用）")
    args = parser.parse_args(argv)

    target = (args.target or RUN_TARGET).lower()
    print(f"RUN_TARGET = {target!r}", flush=True)
    if target in ("baseline", "all"):
        run_baseline(args.device, args.epochs)
    if target in ("ablation", "all"):
        run_ablation(device_str=args.device)


if __name__ == "__main__":
    main()
