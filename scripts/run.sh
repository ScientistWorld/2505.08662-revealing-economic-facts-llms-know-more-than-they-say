#!/bin/bash
# TEMPORARY (red-team iteration): run the whole audit bundle; restored with git afterwards.
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/run_all.sh 2>&1 | tee tmp/redteam/run_all.log
