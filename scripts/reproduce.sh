#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models were already downloaded on an internet-enabled node via
#     scripts/download.sh
#   - Run from any working directory inside this clone
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd "$(dirname "$0")/.."

test -f data/processed/county_economic.csv
test -f data/processed/county_variables.csv
test -f data/downloads/Qwen2.5-7B-Instruct/config.json
bash scripts/method.sh
