#!/bin/bash
# Standard evaluation available during development: the visible-label slice
# (same evaluator as scripts/evaluate_train.sh), written to scoring/scores.json.
#
# Artifact contract: method/outputs/<name>/predictions.csv with columns
#   entity, variable, prediction
# one row per county in data/processed/county_train.csv and
# data/processed/county_test_entities.csv and per variable in
# data/processed/county_variables.csv, prediction in the variable's units.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
mkdir -p scoring
python3 eval/train/evaluate.py --output scoring/scores.json
