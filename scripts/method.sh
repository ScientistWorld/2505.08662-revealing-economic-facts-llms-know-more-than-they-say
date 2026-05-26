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

python3 method/lme_county.py "$@"
bash scripts/evaluate.sh method/outputs/core/predictions.csv
