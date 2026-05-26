#!/bin/bash
# Held-out test-slice evaluation for pre-generated county prediction artifacts.
#
# Mirrors scripts/evaluate.sh's argument shape:
#   bash scripts/evaluate_test.sh [predictions.csv-or-output-dir] [output-json]
#
# When scoring/scores_train.json exists, this scores the same method entries
# discovered by the train slice instead of using a fixed method default.

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd "$(dirname "$0")/.."

mkdir -p scoring

PREDICTIONS="${1:-method/outputs}"
OUTPUT="${2:-scoring/scores_test.json}"
python3 eval/test/evaluate.py \
  --predictions "$PREDICTIONS" \
  --output "$OUTPUT" \
  --train-scores scoring/scores_train.json
