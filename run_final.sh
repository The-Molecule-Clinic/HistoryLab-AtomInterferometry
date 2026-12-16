#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "============================================================"
echo "                 HISTORYLAB FINAL"
echo "============================================================"
echo
echo "Location: $ROOT"
echo

if command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
else
    echo "ERROR: python3 not found"
    exit 1
fi

echo "Python:"
$PYTHON --version
echo

if command -v ollama >/dev/null 2>&1; then
    echo "Ollama:"
    ollama list | head -10
else
    echo "WARNING: Ollama not found. Analysis will continue without Bambino."
fi

echo
echo "------------------------------------------------------------"
echo "1. STANDARD PHYSICAL MODEL"
echo "------------------------------------------------------------"

if [ -f analysis/physical_run.py ]; then
    "$PYTHON" analysis/physical_run.py
elif [ -f hdx001.py ]; then
    "$PYTHON" hdx001.py
else
    echo "ERROR: no physical analysis entry point found."
    exit 1
fi

echo
echo "------------------------------------------------------------"
echo "2. BAMBINO SCIENTIFIC REVIEW"
echo "------------------------------------------------------------"

if [ -f llm/bambino.py ] && command -v ollama >/dev/null 2>&1; then
    "$PYTHON" llm/bambino.py || echo "WARNING: Bambino review failed; physical result preserved."
else
    echo "Bambino review skipped."
fi

echo
echo "------------------------------------------------------------"
echo "3. RESULTS"
echo "------------------------------------------------------------"

LATEST="$(find results -maxdepth 1 -type f -name '*.json' -print 2>/dev/null | sort | tail -1)"

if [ -n "$LATEST" ]; then
    echo "Latest result:"
    echo "  $LATEST"
fi

echo
echo "Reports:"
find reports -maxdepth 1 -type f -print 2>/dev/null | sort | tail -5

echo
echo "============================================================"
echo "                    FINAL STATUS"
echo "============================================================"
echo
echo "HistoryLab completed."
echo
echo "IMPORTANT:"
echo "A computational result is NOT evidence of new physics."
echo "A physical claim requires real experimental data and"
echo "independent systematic-error analysis."
echo
