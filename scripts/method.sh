#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd "$(dirname "$0")/.."

if [ "$#" -eq 0 ]; then
  MODEL_PATH="data/downloads/Qwen2.5-7B-Instruct"
  test -f "${MODEL_PATH}/config.json"
  echo "Running focused compact LME method with ${MODEL_PATH}"
  python3 method/lme_county.py \
    --model-path "${MODEL_PATH}" \
    --limit-variables business_establishments_per_100k \
    --layer-index -16 \
    --pca-components 25 \
    --batch-size 4 \
    --max-new-tokens 10
else
  python3 method/lme_county.py "$@"
fi
bash scripts/evaluate.sh method/outputs/core/predictions.csv
