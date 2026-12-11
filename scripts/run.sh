#!/bin/bash
# TEMPORARY (red-team iteration): rerun the seed-based audit runs after fixing
# the seeded fold assignment; hidden states are reused from tmp/redteam/emb.
set -uo pipefail
cd "$(dirname "$0")/.."
ONLY="ref_seeds weaker_shuffled_embeddings weaker_less_training weaker_small_model paper_layer_nopca bruteforce_tabular_covariates better_more_data better_more_data_paper_layer" \
  bash redteam/run_all.sh 2>&1 | tee tmp/redteam/run_all_seeds.log
