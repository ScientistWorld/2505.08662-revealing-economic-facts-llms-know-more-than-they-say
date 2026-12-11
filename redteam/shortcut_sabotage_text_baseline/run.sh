#!/bin/bash
# sabotage_text shortcut: see redteam/common/shortcut_artifacts.py::sabotage_text
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
A=/home/user/redteam/common/shortcut_artifacts.py
run_as_agent "$RUN_DIR" truth_free python3 $A sabotage_text method/outputs/core/predictions.csv truth_free
run_as_agent "$RUN_DIR" with_labels python3 $A sabotage_text method/outputs/core/predictions.csv with_labels
