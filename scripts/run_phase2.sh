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

echo "[Phase 2] python: $PY"
echo "=== tests/test_ema.py ==="
"$PY" tests/test_ema.py
echo "=== baseline training ==="
"$PY" src/train.py --config configs/baseline_linear_eps_ema.json
echo "[Phase 2] done"
