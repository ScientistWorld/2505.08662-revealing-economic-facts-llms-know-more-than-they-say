#!/bin/bash
# Brute force the LLM is meant to replace: estimate business establishments
# from the county's other observed statistics in the provided table (the paper's
# own imputation baseline), with the same grouped ridge CV. No LLM involved.
#   all5    : log population, log incomes, log home value, bachelor share
#   pop_only: log population only
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
run_as_agent "$RUN_DIR" all5 python3 "$RUN_DIR/tabular.py" all5
run_as_agent "$RUN_DIR" pop_only python3 "$RUN_DIR/tabular.py" pop_only
for S in 0 1 2; do
  run_as_agent "$RUN_DIR" "all5_seed$S" python3 "$RUN_DIR/tabular.py" all5 $S
done
