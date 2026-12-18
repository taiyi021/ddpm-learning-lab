#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "D:/conda_envs/pytorch/python.exe" ]; then
    PY="D:/conda_envs/pytorch/python.exe"
  else
    PY="python"
  fi
fi

echo "[Phase 3] python: $PY"
"$PY" src/sample.py --ckpt experiments/baseline_linear_eps_ema/ckpt_last.pt --seed 123 --n 64
echo "[Phase 3] done"
