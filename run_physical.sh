#!/bin/zsh
set -e

cd "$HOME/HistoryLab"

echo "============================================================"
echo "HistoryLab Physical Model"
echo "============================================================"
echo

echo "Python:"
python3 --version
echo

echo "Running standard physical null model..."
echo

PYTHONPATH="$HOME/HistoryLab" python3 analysis/physical_run.py

echo
echo "Running Bambino scientific review..."
echo

python3 llm/bambino.py

echo
echo "============================================================"
echo "DONE"
echo "============================================================"
echo
echo "Result:"
echo "  ~/HistoryLab/results/HDX-PHYSICAL-001.json"
echo
echo "Bambino report:"
echo "  ~/HistoryLab/reports/HDX-PHYSICAL-001_bambino.txt"
