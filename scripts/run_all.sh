#!/usr/bin/env bash
# 一键复现 DDPM 实验：训练 → 采样与全部图表
# 用法（在仓库根目录执行）：bash scripts/run_all.sh [python解释器]
set -euo pipefail

PYTHON="${1:-python}"
cd "$(dirname "$0")/.."

echo "==> [1/3] 公式与模型自检"
"$PYTHON" tests/test_ddpm.py

echo "==> [2/3] 训练 DDPM（MNIST，16 epochs，RTX 3060 约 11 分钟；无 GPU 会自动回退 CPU，速度更慢）"
"$PYTHON" -m src.train --config configs/default.json

echo "==> [3/3] 反向采样 + 全部图表（outputs/）"
"$PYTHON" -m src.sample --config configs/default.json --checkpoint outputs/checkpoint.pt

echo "==> 完成。输出文件位于 outputs/"
ls -1 outputs
