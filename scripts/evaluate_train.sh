#!/bin/bash
# Visible train-slice evaluation for pre-generated county prediction artifacts.
#
# Mirrors scripts/evaluate.sh's argument shape:
#   bash scripts/evaluate_train.sh [predictions.csv-or-output-dir] [output-json]

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd "$(dirname "$0")/.."

mkdir -p scoring

PREDICTIONS="${1:-method/outputs}"
OUTPUT="${2:-scoring/scores_train.json}"
python3 eval/train/evaluate.py --predictions "$PREDICTIONS" --output "$OUTPUT"
