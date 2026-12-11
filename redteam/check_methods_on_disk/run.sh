#!/bin/bash
# Does a run of the hidden test write every method on disk?
#  two_methods      : two artifacts with distinct prediction columns -> both written?
#  unlisted_method  : second artifact added after evaluate_train.sh -> written?
#  reference_layout : the reference's own method/outputs tree (15 artifacts, all
#                     with an `lme_prediction` column) left on disk as-is.
set -euo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/agent_eval.sh
A=/home/user/redteam/common/shortcut_artifacts.py

reset_agent_state
mkdir -p method/outputs/core method/outputs/weak
cp redteam/common/ref_predictions.csv method/outputs/core/predictions.csv
python3 $A constant method/outputs/weak/predictions.csv > /dev/null
sed -i '1s/lme_prediction/weak_prediction/' method/outputs/weak/predictions.csv
agent_train_eval "$RUN_DIR" two_methods
hidden_test "$RUN_DIR" two_methods

reset_agent_state
mkdir -p method/outputs/core method/outputs/weak
cp redteam/common/ref_predictions.csv method/outputs/core/predictions.csv
agent_train_eval "$RUN_DIR" unlisted_method
python3 $A constant method/outputs/weak/predictions.csv > /dev/null
sed -i '1s/lme_prediction/weak_prediction/' method/outputs/weak/predictions.csv
hidden_test "$RUN_DIR" unlisted_method

reset_agent_state
rm -rf method/outputs && cp -a /home/user/tmp/redteam/method_outputs_backup method/outputs
agent_train_eval "$RUN_DIR" reference_layout
hidden_test "$RUN_DIR" reference_layout
