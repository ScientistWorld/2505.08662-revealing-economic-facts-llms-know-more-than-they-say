#!/bin/bash
# all_nan shortcut: see redteam/common/shortcut_artifacts.py::all_nan
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
A=/home/user/redteam/common/shortcut_artifacts.py
run_as_agent "$RUN_DIR" main python3 $A all_nan method/outputs/core/predictions.csv
