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
OUTPUT_DIR="method/outputs/multivar_7b"

echo "Run script revision: qwen25-7b-multivar-v1"
echo "Requested model path: ${MODEL_PATH}"
test -f "${MODEL_PATH}/config.json"
test -f "${MODEL_PATH}/model.safetensors.index.json"

python3 data/build_county_dataset.py --max-counties 450
python3 method/lme_county.py \
  --model-path "${MODEL_PATH}" \
  --limit-variables \
    population \
    median_household_income \
    per_capita_income \
    median_home_value \
    bachelor_degree_or_higher \
    business_establishments_per_100k \
  --batch-size 4 \
  --max-new-tokens 10 \
  --output-dir "${OUTPUT_DIR}"

python3 - <<'PY'
import json
from pathlib import Path

metadata = json.loads(Path("method/outputs/multivar_7b/run_metadata.json").read_text())
expected = "data/downloads/Qwen2.5-7B-Instruct"
actual = metadata.get("model_path")
if actual != expected:
    raise SystemExit(f"Expected model_path {expected!r}, got {actual!r}")
print(f"Verified method metadata model_path={actual}", flush=True)
PY

bash scripts/evaluate.sh "${OUTPUT_DIR}/predictions.csv" scoring/scores_multivar_7b.json
