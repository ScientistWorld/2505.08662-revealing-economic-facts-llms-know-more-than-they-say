#!/bin/bash
# Visible-slice evaluation: scores every method artifact under
# method/outputs/**/predictions.csv on the visible-label states (the method
# should predict these out-of-fold). Same metrics and contract as the hidden
# test. Runs with no arguments and writes scoring/scores_train.json.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_train.json
python3 eval/train/evaluate.py --output scoring/scores_train.json
