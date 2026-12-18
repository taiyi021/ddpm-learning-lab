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

echo "[Phase 1] python: $PY"
for t in tests/test_schedule.py tests/test_shapes.py tests/test_overfit_one_batch.py; do
  echo "=== $t ==="
  "$PY" "$t"
done
echo "[Phase 1] all smoke tests passed"
