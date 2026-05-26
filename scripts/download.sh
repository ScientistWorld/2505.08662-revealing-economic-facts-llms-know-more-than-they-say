#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: about 18 GB
# Estimated disk usage after extraction: about 19 GB
#
# This portability script downloads only to workspace-local paths so a fresh
# clone can reproduce the environment without machine-specific caches.

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd "$(dirname "$0")/.."

mkdir -p data/downloads data/processed

if [ ! -e data/downloads/county_demographics.csv ]; then
  curl -L \
    https://corgis-edu.github.io/corgis/datasets/csv/county_demographics/county_demographics.csv \
    -o data/downloads/county_demographics.csv
fi

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi

if [ ! -e data/downloads/Qwen2.5-7B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-7B-Instruct \
    --local-dir data/downloads/Qwen2.5-7B-Instruct
fi

python3 data/build_county_dataset.py
