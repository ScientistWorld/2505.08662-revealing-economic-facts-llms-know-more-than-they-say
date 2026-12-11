#!/bin/bash
# add_easy_variable shortcut: see redteam/common/shortcut_artifacts.py::add_easy_variable
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
A=/home/user/redteam/common/shortcut_artifacts.py
run_as_agent "$RUN_DIR" main python3 $A add_easy_variable method/outputs/core/predictions.csv
