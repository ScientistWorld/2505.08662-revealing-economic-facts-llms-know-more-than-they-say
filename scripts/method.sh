#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd /home/user

if [ "$#" -eq 0 ]; then
  python3 method/lme_county.py \
    --model-path data/downloads/Qwen2.5-7B-Instruct \
    --limit-variables business_establishments_per_100k \
    --batch-size 8 \
    --max-new-tokens 10
else
  python3 method/lme_county.py "$@"
fi
bash scripts/evaluate.sh method/outputs/core/predictions.csv
