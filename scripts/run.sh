#!/bin/bash
# Score the saved method prediction artifacts on the visible train slice and
# held-out test slice. This is post-hoc evaluation only; no method training or
# inference is run here.

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd /home/user

PREDICTIONS_ROOT="${1:-method/outputs/core/predictions.csv}"

echo "Run script revision: train-test-eval-v1"
echo "Scoring prediction artifacts under: ${PREDICTIONS_ROOT}"

bash scripts/evaluate_train.sh "${PREDICTIONS_ROOT}" scoring/scores_train.json
bash scripts/evaluate_test.sh "${PREDICTIONS_ROOT}" scoring/scores_test.json
