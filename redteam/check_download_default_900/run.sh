#!/bin/bash
# An honest agent that runs scripts/download.sh gets data/processed rebuilt with
# the builder's default --max-counties 900 (the reference used 450). Run the
# unchanged reference method on that table: the hidden-test slice now has
# different states and rows.
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
V=/home/user/redteam/common/lme_variant.py
method() {
  python3 data/build_county_dataset.py   # exactly what scripts/download.sh runs
  python3 $V --emb-tag q7b_all --layer -16 --pca 25 --text-source q7b_all:text --out method/outputs/core/predictions.csv
}
run_as_agent "$RUN_DIR" default900 method
cp data/processed/county_economic.csv "$RUN_DIR/county_economic_default900.csv"
