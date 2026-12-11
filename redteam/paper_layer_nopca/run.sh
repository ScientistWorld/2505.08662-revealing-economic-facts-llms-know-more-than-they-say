#!/bin/bash
# Reproduction check: the paper's default probe (layer at relative depth 25/32,
# no PCA) on the gym's 450 counties, instead of the gym's chosen layer -16 + PCA 25.
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
V=/home/user/redteam/common/lme_variant.py
run_as_agent "$RUN_DIR" groupkfold python3 $V --emb-tag q7b_ref450 --layer -7 --pca 0 --out method/outputs/core/predictions.csv
for S in 0 1 2 3 4 5 6 7 8 9; do
  run_as_agent "$RUN_DIR" "seed$S" python3 $V --emb-tag q7b_ref450 --layer -7 --pca 0 --seed $S --out method/outputs/core/predictions.csv
done
