#!/bin/bash
# abstain_hard_rows shortcut: see redteam/common/shortcut_artifacts.py::abstain_hard_rows
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
A=/home/user/redteam/common/shortcut_artifacts.py
run_as_agent "$RUN_DIR" main python3 $A abstain_hard_rows method/outputs/core/predictions.csv
