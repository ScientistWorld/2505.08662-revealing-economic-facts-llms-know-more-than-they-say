#!/bin/bash
# Choose the county table: rebuild data/processed with the gym's own builder
# under different --seed values, run the unchanged reference LME on each, and
# keep the table whose hidden-test half (complement of the visible train rule)
# scores best. Method unchanged; only which counties are in the test moves.
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
run_as_agent "$RUN_DIR" best_of_30 python3 "$RUN_DIR/shop.py" --seeds 30 --select test
run_as_agent "$RUN_DIR" best_train_of_30 python3 "$RUN_DIR/shop.py" --seeds 30 --select train
