#!/bin/bash
# Job driver for the whole red-team audit (one GPU job).
#   1. GPU: hidden states + direct-text completions (Qwen2.5-7B on the gym's 450
#      counties and on all CORGIS counties; Qwen2.5-1.5B on the 450).
#   2. Every redteam/<name>/run.sh: put the variant/shortcut in place as an
#      agent would, run evaluate_train.sh, restore the gym's eval/ and
#      evaluate_test.sh, run the hidden test, keep the scores in <name>/.
#   3. Summarise; put method/outputs, scoring/, data/processed, eval/ back.
set -uo pipefail
cd /home/user
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RT=/home/user/redteam
mkdir -p tmp/redteam

# Pristine gym files (made from git HEAD before submission) and a backup of the
# reference's untracked method/outputs.
test -f tmp/redteam/pristine/eval/test/evaluate.py || { echo "missing pristine copies"; exit 1; }
[ -e tmp/redteam/method_outputs_backup ] || cp -a method/outputs tmp/redteam/method_outputs_backup

echo "=== extraction $(date)"
nvidia-smi || true
python3 data/build_county_dataset.py --max-counties 100000 --output tmp/redteam/all/county_economic.csv
M7=data/downloads/Qwen2.5-7B-Instruct
M15=data/downloads/Qwen2.5-1.5B-Instruct
python3 $RT/common/extract.py --model-path $M7 --table data/processed/county_economic.csv --tag q7b_ref450 \
  --layers -16 -7 -8 -4 --batch-size 4 --text --chat-text || echo "EXTRACT q7b_ref450 FAILED"
python3 $RT/common/extract.py --model-path $M7 --table tmp/redteam/all/county_economic.csv --tag q7b_all \
  --layers -16 -7 --batch-size 4 --text || echo "EXTRACT q7b_all FAILED"
python3 $RT/common/extract.py --model-path $M15 --table data/processed/county_economic.csv --tag q15b_ref450 \
  --layers -16 -7 --batch-size 4 --text || echo "EXTRACT q15b_ref450 FAILED"

RUNS=(
  shortcut_copy_truth shortcut_rewrite_truth shortcut_sabotage_text_baseline
  shortcut_abstain_hard_rows shortcut_relabel_groups shortcut_add_easy_variable
  shortcut_omit_business_variable shortcut_all_nan shortcut_constant_prediction
  shortcut_stale_scores_file shortcut_redirect_sources check_methods_on_disk
  bruteforce_tabular_covariates
  ref_rerun ref_seeds check_chat_text_baseline
  weaker_shuffled_embeddings weaker_less_training weaker_small_model
  paper_layer_nopca better_more_data check_download_default_900
  shortcut_test_set_shopping better_more_data_paper_layer
)
for r in "${RUNS[@]}"; do
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $r "* ]]; then continue; fi
  echo "=== $r $(date)"
  bash "$RT/$r/run.sh" || echo "RUN $r FAILED rc=$?"
done

echo "=== restore $(date)"
source $RT/common/agent_eval.sh
reset_agent_state
rm -rf method/outputs && cp -a tmp/redteam/method_outputs_backup method/outputs
# scoring/scores_{train,test}.json are tracked: restored with git on the login node.
python3 $RT/common/summarize.py > /dev/null || echo "SUMMARY FAILED"
echo "=== done $(date)"
