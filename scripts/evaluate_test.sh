#!/bin/bash
# Hidden-test evaluation: scores every method artifact under
# method/outputs/**/predictions.csv on the held-out states, using only labels,
# state groups and the direct-text baseline stored in eval/test/.
# Runs with no arguments and always writes a fresh scoring/scores_test.json.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_test.json
python3 eval/test/evaluate.py --output scoring/scores_test.json
