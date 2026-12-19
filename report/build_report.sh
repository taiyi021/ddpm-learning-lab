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

if [ -d "$ROOT/../.buildtools/pylibs" ]; then
  if command -v cygpath >/dev/null 2>&1; then
    PYLIB_WIN="$(cygpath -m "$ROOT/../.buildtools/pylibs")"
    PY_SEP=";"
  else
    PYLIB_WIN="$ROOT/../.buildtools/pylibs"
    PY_SEP=":"
  fi
  export PYTHONPATH="$PYLIB_WIN${PYTHONPATH:+$PY_SEP$PYTHONPATH}"
fi

echo "[report 1/4] collect results"
"$PY" scripts/collect_results.py

echo "[report 2/4] pandoc -> MathML HTML + TOC"
"$PY" report/build.py

echo "[report 3/4] Paged.js + Edge print PDF"
node report/render_pdf.js

echo "[report 4/4] verify PDF + sample pages"
"$PY" report/verify_pdf.py || true

echo "done: report/ddpm_learning_report.pdf"
