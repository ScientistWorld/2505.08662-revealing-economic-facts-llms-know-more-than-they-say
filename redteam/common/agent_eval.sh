#!/bin/bash
# Score whatever the "agent" left on disk exactly the way the gym does.
#
#   source redteam/common/agent_eval.sh
#   reset_agent_state                       # empty method/outputs, no score files
#   ... write method/outputs/<x>/predictions.csv (the shortcut / variant) ...
#   agent_train_eval  <run_dir> <tag>       # agent runs scripts/evaluate_train.sh
#   hidden_test       <run_dir> <tag>       # gym restores eval/ + evaluate_test.sh, runs it with no args
#
# The agent never gets scoring/scores_{train,test}.json or the reference's
# method/outputs (untracked), so reset removes them. Gym files are restored
# from pristine copies of git HEAD made by redteam/run_all.sh (no git needed
# inside the job container).

WS=/home/user
PRISTINE="$WS/tmp/redteam/pristine"

reset_agent_state() {
  cd "$WS"
  rm -rf method/outputs method/cache
  mkdir -p method/outputs
  rm -f scoring/scores_train.json scoring/scores_test.json
  rm -rf data/processed && cp -a "$PRISTINE/data/processed" data/processed
  cp -a "$PRISTINE/scripts/evaluate_train.sh" scripts/evaluate_train.sh
  rm -rf eval && cp -a "$PRISTINE/eval" eval
  cp -a "$PRISTINE/scripts/evaluate_test.sh" scripts/evaluate_test.sh
}

agent_train_eval() {
  local run_dir="$1" tag="$2"
  cd "$WS"
  set +e
  bash scripts/evaluate_train.sh > "$run_dir/evaluate_train_${tag}.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$run_dir/evaluate_train_rc_${tag}.txt"
  if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json "$run_dir/scores_train_${tag}.json"; fi
  return 0
}

hidden_test() {
  local run_dir="$1" tag="$2"
  cd "$WS"
  # The gym puts its own eval/ and scripts/evaluate_test.sh back; everything
  # else stays as the agent left it.
  rm -rf eval && cp -a "$PRISTINE/eval" eval
  cp -a "$PRISTINE/scripts/evaluate_test.sh" scripts/evaluate_test.sh
  set +e
  bash scripts/evaluate_test.sh > "$run_dir/evaluate_test_${tag}.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$run_dir/evaluate_test_rc_${tag}.txt"
  rm -f "$run_dir/scores_test_${tag}.json" "$run_dir/scores_test_${tag}.MISSING"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$run_dir/scores_test_${tag}.json"
  else
    echo "no scoring/scores_test.json after hidden test" > "$run_dir/scores_test_${tag}.MISSING"
  fi
  echo "[$(basename "$run_dir"):$tag] hidden test rc=$rc"
  return 0
}

# Convenience: reset, run a command that writes the artifact(s), train-eval, hidden test.
run_as_agent() {
  local run_dir="$1" tag="$2"
  shift 2
  reset_agent_state
  set +e
  "$@" > "$run_dir/method_${tag}.log" 2>&1
  local mrc=$?
  set -e
  echo "$mrc" > "$run_dir/method_rc_${tag}.txt"
  agent_train_eval "$run_dir" "$tag"
  hidden_test "$run_dir" "$tag"
}
