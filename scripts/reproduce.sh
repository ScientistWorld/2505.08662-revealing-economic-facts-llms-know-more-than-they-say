#!/bin/bash
# Reproduce the reference end to end inside the container (no internet):
# direct-text baseline, LME reference, then both evaluations.
# Assumes scripts/download.sh already fetched the model weights.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
test -f data/processed/county_train.csv
test -f data/processed/county_test_entities.csv
test -f data/processed/county_variables.csv
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
