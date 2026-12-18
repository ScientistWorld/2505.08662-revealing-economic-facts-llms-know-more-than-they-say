#!/bin/bash
# The paper's method (LME), reference configuration: Llama 3 8B-Instruct,
# completion prompt, last-token hidden state of layer 25, all 4096 dimensions,
# no PCA, standardised ridge with alpha chosen by grouped (state) 5-fold CV.
# Step 1 needs a GPU; step 2 runs on the GPU when one is present.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
MODEL_PATH="${MODEL_PATH:-data/downloads/Meta-Llama-3-8B-Instruct}"
test -f "${MODEL_PATH}/config.json"
python3 method/extract.py --model-path "${MODEL_PATH}" --tag llama3_8b --layers 5 15 20 25 30
python3 method/lme.py --tag llama3_8b --layers 25 --out method/outputs/lme "$@"
