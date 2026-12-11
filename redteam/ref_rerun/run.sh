#!/bin/bash
# Reference config (Qwen2.5-7B, layer -16, PCA 25, sklearn GroupKFold) rebuilt
# from freshly extracted hidden states, to check the reference reproduces.
#   groupkfold         : hidden states extracted exactly like the reference (450 rows, batch 4)
#   groupkfold_allbatch: same 450 counties, hidden states taken from the all-county
#                        extraction (different padding batches -> fp16 numeric noise only)
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
V=/home/user/redteam/common/lme_variant.py
run_as_agent "$RUN_DIR" groupkfold python3 $V --emb-tag q7b_ref450 --layer -16 --pca 25 --out method/outputs/core/predictions.csv
run_as_agent "$RUN_DIR" groupkfold_allbatch python3 $V --emb-tag q7b_all --layer -16 --pca 25 --out method/outputs/core/predictions.csv
