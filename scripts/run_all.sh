#!/usr/bin/env bash
# 一键复现：自检 → 基础实验（训练 + 采样）→ 5 组消融（训练 + 采样 + 汇总表/图）
# 用法（仓库根目录）：bash scripts/run_all.sh [python解释器]
# 只跑部分：bash scripts/run_all.sh python ablation-only [--only 组名]
set -euo pipefail

PYTHON="${1:-python}"
MODE="${2:-all}"
cd "$(dirname "$0")/.."

echo "==> [1/3] 公式 / 模型 / 配置自检"
"$PYTHON" tests/test_ddpm.py

if [ "$MODE" != "ablation-only" ]; then
  echo "==> [2/3] 基础实验：训练 16 epoch（RTX 3060 约 11 分钟；CPU 请先加 --epochs 2 试跑）"
  "$PYTHON" -m src.train  --config baseline
  echo "==> 基础实验：反向采样与图表（约 1 分钟）"
  "$PYTHON" -m src.sample --config baseline
fi

shift $(( $# > 1 ? 2 : $# )) || true
echo "==> [3/3] 5 组消融（训练 4 个变体 + 4 个采样变体，约 20 分钟；已有 checkpoint 自动跳过训练）"
"$PYTHON" -m src.ablation "$@"

echo "==> 完成。输出：outputs/baseline/ 与 outputs/ablation/"
ls -1 outputs/baseline outputs/ablation
