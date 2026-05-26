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
BASE_OUTPUT_DIR="method/outputs/multivar_7b"
SWEEP_ROOT="method/outputs/layer_sweep_7b"

echo "Run script revision: qwen25-7b-layer-sweep-v1"
echo "Requested model path: ${MODEL_PATH}"
test -f "${MODEL_PATH}/config.json"
test -f "${MODEL_PATH}/model.safetensors.index.json"

python3 data/build_county_dataset.py --max-counties 450

COMMON_ARGS=(
  --model-path "${MODEL_PATH}"
  --limit-variables
    population
    median_household_income
    per_capita_income
    median_home_value
    bachelor_degree_or_higher
    business_establishments_per_100k
  --batch-size 4
  --max-new-tokens 10
)

if [ ! -f "${BASE_OUTPUT_DIR}/predictions.csv" ]; then
  python3 method/lme_county.py \
    "${COMMON_ARGS[@]}" \
    --layer-index -8 \
    --output-dir "${BASE_OUTPUT_DIR}"
fi

mkdir -p "${SWEEP_ROOT}"
for LAYER in -16 -12 -8 -4; do
  OUT_DIR="${SWEEP_ROOT}/layer_${LAYER#-}"
  if [ "${LAYER}" = "-8" ] && [ -f "${BASE_OUTPUT_DIR}/predictions.csv" ]; then
    mkdir -p "${OUT_DIR}"
    cp "${BASE_OUTPUT_DIR}/predictions.csv" "${OUT_DIR}/predictions.csv"
    cp "${BASE_OUTPUT_DIR}/run_metadata.json" "${OUT_DIR}/run_metadata.json"
  else
    python3 method/lme_county.py \
      "${COMMON_ARGS[@]}" \
      --layer-index "${LAYER}" \
      --skip-text \
      --output-dir "${OUT_DIR}"
  fi
done

python3 - <<'PY'
from pathlib import Path
import json
import math
import subprocess
import pandas as pd

root = Path("method/outputs/layer_sweep_7b")
base = pd.read_csv("method/outputs/multivar_7b/predictions.csv")
text_cols = ["text_prediction_raw", "text_prediction_transformed", "text_output"]
summary = {}
best_layer = None
best_mean = -math.inf

for pred_path in sorted(root.glob("layer_*/predictions.csv")):
    layer_name = pred_path.parent.name
    pred = pd.read_csv(pred_path)
    if pred[text_cols].isna().all().all() or (pred["text_output"].fillna("") == "").all():
        pred = pred.drop(columns=text_cols)
        pred = pred.merge(
            base[["variable", "entity", *text_cols]],
            on=["variable", "entity"],
            how="left",
            validate="one_to_one",
        )
        pred.to_csv(pred_path, index=False)

    score_path = Path("scoring") / f"scores_{layer_name}_7b.json"
    subprocess.run(["bash", "scripts/evaluate.sh", str(pred_path), str(score_path)], check=True)
    scores = json.loads(score_path.read_text())
    mean = scores["experiments"]["compact_county_statistics_core"]["results"]["lme"]["mean_spearman"]
    gain = scores["experiments"]["compact_county_statistics_core"]["results"]["lme"]["spearman_gain_vs_text"]
    summary[layer_name] = {"mean_spearman": mean, "spearman_gain_vs_text": gain}
    if mean > best_mean:
        best_mean = mean
        best_layer = layer_name

Path("scoring/layer_sweep_7b_summary.json").write_text(json.dumps({
    "best_layer_by_mean_spearman": best_layer,
    "layers": summary,
}, indent=2))
print(json.dumps({"best_layer": best_layer, "best_mean_spearman": best_mean, "layers": summary}, indent=2), flush=True)
PY
