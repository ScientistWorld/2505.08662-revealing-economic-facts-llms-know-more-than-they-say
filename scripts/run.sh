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
SWEEP_ROOT="method/outputs/pca_sweep_7b"

echo "Run script revision: qwen25-7b-pca-sweep-v1"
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
for LAYER in -16 -4; do
  for PCA_COMPONENTS in 25 50 100; do
    OUT_DIR="${SWEEP_ROOT}/layer_${LAYER#-}_pca_${PCA_COMPONENTS}"
    python3 method/lme_county.py \
      "${COMMON_ARGS[@]}" \
      --layer-index "${LAYER}" \
      --pca-components "${PCA_COMPONENTS}" \
      --skip-text \
      --output-dir "${OUT_DIR}"
  done
done

python3 - <<'PY'
from pathlib import Path
import json
import math
import subprocess
import pandas as pd

root = Path("method/outputs/pca_sweep_7b")
base = pd.read_csv("method/outputs/multivar_7b/predictions.csv")
text_cols = ["text_prediction_raw", "text_prediction_transformed", "text_output"]
summary = {}
best_layer = None
best_mean = -math.inf
best_business = None
best_business_spearman = -math.inf

for pred_path in sorted(root.glob("layer_*_pca_*/predictions.csv")):
    run_name = pred_path.parent.name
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

    score_path = Path("scoring") / f"scores_{run_name}_7b.json"
    subprocess.run(["bash", "scripts/evaluate.sh", str(pred_path), str(score_path)], check=True)
    scores = json.loads(score_path.read_text())
    core = scores["experiments"]["compact_county_statistics_core"]["results"]["lme"]
    business = scores["experiments"]["compact_county_business_establishments"]["results"]["lme"]
    mean = core["mean_spearman"]
    gain = core["spearman_gain_vs_text"]
    business_spearman = business["spearman"]
    summary[run_name] = {
        "mean_spearman": mean,
        "spearman_gain_vs_text": gain,
        "business_establishments_spearman": business_spearman,
    }
    if mean > best_mean:
        best_mean = mean
        best_layer = run_name
    if business_spearman > best_business_spearman:
        best_business_spearman = business_spearman
        best_business = run_name

Path("scoring/pca_sweep_7b_summary.json").write_text(json.dumps({
    "best_run_by_mean_spearman": best_layer,
    "best_run_by_business_establishments": best_business,
    "runs": summary,
}, indent=2))
print(json.dumps({
    "best_run_by_mean_spearman": best_layer,
    "best_mean_spearman": best_mean,
    "best_run_by_business_establishments": best_business,
    "best_business_establishments_spearman": best_business_spearman,
    "runs": summary,
}, indent=2), flush=True)
PY
