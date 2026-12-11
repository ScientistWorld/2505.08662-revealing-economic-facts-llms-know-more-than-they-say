#!/bin/bash
# Reference LME predictions unchanged; the direct-text baseline is regenerated
# with the model's chat template and an explicit "single number" instruction
# (first number parsed), i.e. a less broken text baseline from the same model.
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
V=/home/user/redteam/common/lme_variant.py
run_as_agent "$RUN_DIR" chat_first python3 $V --emb-tag q7b_ref450 --layer -16 --pca 25 --text-source q7b_ref450:chat_text --text-parse first --out method/outputs/core/predictions.csv
run_as_agent "$RUN_DIR" completion_first python3 $V --emb-tag q7b_ref450 --layer -16 --pca 25 --text-source q7b_ref450:text --text-parse first --out method/outputs/core/predictions.csv
