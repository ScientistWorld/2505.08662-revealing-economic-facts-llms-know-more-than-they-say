#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd /home/user

MODEL_PATH="data/downloads/Qwen2.5-7B-Instruct"
OUTPUT_DIR="method/outputs/core"

echo "Run script revision: qwen25-7b-focused-core-v2"
echo "Requested model path: ${MODEL_PATH}"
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
