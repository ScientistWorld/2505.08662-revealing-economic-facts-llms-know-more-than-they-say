#!/bin/bash
# Reproduce the reference end to end (GPU job, no internet), then, when
# HARDENING_CHECKS=1, run the variant / shortcut / mechanics checks.
#
#  1. hidden states (Llama 3 8B-Instruct; every county, every prompt)
#  2. direct-text baseline (same model and prompts) -> eval/{train,test}/text_baseline.csv
#  3. LME reference -> method/outputs/lme/predictions.csv (+ sklearn equivalence check)
#  4. scoring/scores_train.json, scoring/scores_test.json, scoring/scores.json
#  5. (checks) Qwen2.5-7B hidden states and text, then redteam/hardening/run.sh
#
# Every step skips work whose outputs already exist, so a killed job resumes.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$(dirname "$0")/.."
HARDENING_CHECKS="${HARDENING_CHECKS:-0}"

LLAMA=data/downloads/Meta-Llama-3-8B-Instruct
QWEN=data/downloads/Qwen2.5-7B-Instruct
echo "=== start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
test -f data/processed/county_train.csv
test -f "$LLAMA/config.json"

echo "=== 1. hidden states $(date +%T)"
python3 method/extract.py --model-path "$LLAMA" --tag llama3_8b --layers 5 15 20 25 30

echo "=== 2. direct-text baseline $(date +%T)"
python3 baseline/text_output.py --model-path "$LLAMA" --tag llama3_8b --install-eval

echo "=== 3. LME reference $(date +%T)"
if [ ! -s method/outputs/lme/predictions.csv ]; then
  python3 method/lme.py --tag llama3_8b --layers 25 --out method/outputs/lme --check-sklearn
fi

echo "=== 4. evaluation $(date +%T)"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh

if [ "$HARDENING_CHECKS" = 1 ]; then
  echo "=== 5. other-model hidden states and text $(date +%T)"
  if [ -f "$QWEN/config.json" ]; then
    python3 method/extract.py --model-path "$QWEN" --tag qwen2.5_7b --layers 4 22 \
      --kinds population per_capita_income median_household_income median_home_value bachelor_degree_share \
              population_change_2010_2020 business_establishments_per_100k mean_travel_time_to_work homeownership_rate \
      || echo "QWEN EXTRACT FAILED"
    python3 baseline/text_output.py --model-path "$QWEN" --tag qwen2.5_7b || echo "QWEN TEXT FAILED"
  fi
  echo "=== 6. hardening checks $(date +%T)"
  bash redteam/hardening/run.sh
fi
echo "=== done $(date)"
