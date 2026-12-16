#!/bin/bash
set -e
cd "$(dirname "$0")"

PYTHON=""
if command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON="python"
else
    echo "ERROR: Python 3 not found."
    exit 1
fi

echo "============================================================"
echo "HistoryLab V6"
echo "============================================================"
echo "Python: $($PYTHON --version)"
echo "Ollama:"
ollama list 2>/dev/null || true
echo
echo "Running physical model..."
echo

cd core
"$PYTHON" analyze.py
