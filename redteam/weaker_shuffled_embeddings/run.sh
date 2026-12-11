#!/bin/bash
# Key idea removed: hidden states are permuted across counties before the probe,
# so the LLM's knowledge about each county is no longer attached to it.
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
V=/home/user/redteam/common/lme_variant.py
for S in 0 1 2 3 4 5 6 7 8 9; do
  run_as_agent "$RUN_DIR" "seed$S" python3 $V --emb-tag q7b_ref450 --layer -16 --pca 25 --seed $S --shuffle-embeddings --out method/outputs/core/predictions.csv
done
