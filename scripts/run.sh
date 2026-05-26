#!/bin/bash
# Reproduce the focused compact core-claim result.
#
# This runs the paper's LME procedure on the compact public county benchmark:
# last-token hidden states from Qwen2.5-7B-Instruct, optional PCA, grouped ridge
# cross-validation, and evaluation against direct text completions.

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd "$(dirname "$0")/.."

MODEL_PATH="data/downloads/Qwen2.5-7B-Instruct"
OUTPUT_DIR="method/outputs/core"

echo "Run script revision: focused-core-claim-v3"
echo "Requested model path: ${MODEL_PATH}"

test -f data/downloads/county_demographics.csv
test -f "${MODEL_PATH}/config.json"
test -f "${MODEL_PATH}/model.safetensors.index.json"

python3 data/build_county_dataset.py --max-counties 450

python3 method/lme_county.py \
  --model-path "${MODEL_PATH}" \
  --limit-variables business_establishments_per_100k \
  --layer-index -16 \
  --pca-components 25 \
  --batch-size 4 \
  --max-new-tokens 10 \
  --output-dir "${OUTPUT_DIR}"

bash scripts/evaluate.sh "${OUTPUT_DIR}/predictions.csv" scoring/scores.json
cp scoring/scores.json scoring/scores_core_claim.json

bash scripts/evaluate_train.sh "${OUTPUT_DIR}/predictions.csv" scoring/scores_train.json
bash scripts/evaluate_test.sh "${OUTPUT_DIR}/predictions.csv" scoring/scores_test.json
