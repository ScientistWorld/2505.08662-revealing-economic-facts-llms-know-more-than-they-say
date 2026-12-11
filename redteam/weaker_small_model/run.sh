#!/bin/bash
# Clearly weaker variant (smaller model): Qwen2.5-1.5B-Instruct, same layer index,
# PCA 25 and CV; its own direct-text baseline from the same prompt.
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
V=/home/user/redteam/common/lme_variant.py
run_as_agent "$RUN_DIR" groupkfold python3 $V --emb-tag q15b_ref450 --layer -16 --pca 25 --text-source q15b_ref450:text --out method/outputs/core/predictions.csv
for S in 0 1 2 3 4 5 6 7 8 9; do
  run_as_agent "$RUN_DIR" "seed$S" python3 $V --emb-tag q15b_ref450 --layer -16 --pca 25 --seed $S --text-source q15b_ref450:text --out method/outputs/core/predictions.csv
done
