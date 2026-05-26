#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

python3 data/build_county_dataset.py --max-counties 320
python3 method/lme_county.py \
  --limit-variables population median_household_income per_capita_income \
  --output-dir method/outputs/core
bash scripts/evaluate.sh method/outputs/core/predictions.csv
