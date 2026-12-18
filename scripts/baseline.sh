#!/bin/bash
# Direct-text baseline (the paper's comparison point): greedy completions of the
# same prompts by the same model, parsed into numbers. --install-eval writes the
# fixed baseline files used by both evaluators. Needs a GPU.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
MODEL_PATH="${MODEL_PATH:-data/downloads/Meta-Llama-3-8B-Instruct}"
test -f "${MODEL_PATH}/config.json"
python3 baseline/text_output.py --model-path "${MODEL_PATH}" --tag llama3_8b --install-eval
