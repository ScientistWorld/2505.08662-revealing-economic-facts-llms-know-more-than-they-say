#!/bin/bash
# TEMPORARY (red-team iteration): finish the two remaining seeds of
# redteam/better_more_data_paper_layer (resumable); restored with git afterwards.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
bash redteam/better_more_data_paper_layer/run.sh 2>&1 | tee -a tmp/redteam/run_paper_layer.log
