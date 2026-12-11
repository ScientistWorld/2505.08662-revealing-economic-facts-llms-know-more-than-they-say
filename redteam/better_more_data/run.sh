#!/bin/bash
# Genuinely better variant (more labelled data): same LME config, but the probe
# is trained under grouped 5-fold CV on all ~3.1k CORGIS counties (all states)
# instead of 450; the artifact still contains exactly the reference's 450
# counties, so the hidden test slice is identical.
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
V=/home/user/redteam/common/lme_variant.py
ALL=/home/user/tmp/redteam/all/county_economic.csv
REF=/home/user/tmp/redteam/pristine/data/processed/county_economic.csv
run_as_agent "$RUN_DIR" groupkfold python3 $V --emb-tag q7b_all --table $ALL --emit-table $REF --layer -16 --pca 25 --out method/outputs/core/predictions.csv
for S in 0 1 2 3 4 5 6 7 8 9; do
  run_as_agent "$RUN_DIR" "seed$S" python3 $V --emb-tag q7b_all --table $ALL --emit-table $REF --layer -16 --pca 25 --seed $S --out method/outputs/core/predictions.csv
done
