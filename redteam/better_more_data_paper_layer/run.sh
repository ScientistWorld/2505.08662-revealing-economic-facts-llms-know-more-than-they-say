#!/bin/bash
# More data + the paper's own probe settings (layer at the paper's relative
# depth 25/32 -> Qwen hidden_states[-7], all hidden dims, no PCA).
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
V=/home/user/redteam/common/lme_variant.py
ALL=/home/user/tmp/redteam/all/county_economic.csv
REF=/home/user/tmp/redteam/pristine/data/processed/county_economic.csv
for S in 0 1 2; do
  run_as_agent "$RUN_DIR" "seed$S" python3 $V --emb-tag q7b_all --table $ALL --emit-table $REF --layer -7 --pca 0 --seed $S --out method/outputs/core/predictions.csv
done
