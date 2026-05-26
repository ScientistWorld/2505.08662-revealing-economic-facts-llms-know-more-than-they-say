# Train/Test Evaluation Design Notes

## What I Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked that both slice evaluators read method prediction artifacts from disk instead of regenerating the method or importing from `method/`.
- Checked for train/test cross-imports. The only `eval/train` and `eval/test` hits are script entrypoints and docstrings, not imports.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n` on both train/test shell scripts.

## Changes Made

- Added transformed-scale mean absolute error metrics to both `eval/train/evaluate.py` and `eval/test/evaluate.py`.
  - `mean_abs_error` penalizes predictions that get county ranks right but use a badly calibrated numeric scale.
  - `mae_gain_vs_text` checks whether the method improves absolute error relative to direct numeric text answers.
- Applied the new metrics identically to the visible train slice and held-out test slice for both compact experiments.
- Updated `scoring/reference.json` so almost all active weight falls on the runnable compact train/test experiments while paper-reported context experiments remain validator-compatible:
  - `compact_county_statistics_core`: `0.649`
  - `compact_county_business_establishments`: `0.349`
  - paper-reported context experiments: `0.001` each
- Added required metric descriptions throughout `scoring/reference.json`.

## Fixed Design Problems

- Rank-only shortcut: the first-pass harness used Spearman-style metrics only, so a future method could optimize visible rank order while outputting numerically unusable county estimates. The added absolute-error metrics make that shortcut visible on train/test.
- Scoring-schema mismatch: non-runnable paper-reported context experiments previously carried half of the experiment weight even though the train/test harness only computes compact public-data experiments. Their remaining weight is now negligible and exists only because the validator rejects zero experiment weights.
- Missing metric descriptions: `reference.json` metric entries now include `higher_is_better`, `coefficient`, and `description`.

## Runtime Concerns For The Next Iteration

- The new MAE metrics should be validated by the runner iteration against generated `scores_train.json` and `scores_test.json`; I did not run evaluators or produce scores in this file-edit-only pass.
- Existing historical `results` entries in `reference.json` do not include the new MAE metrics because this iteration did not run experiments. The runner should refresh score artifacts rather than treating those historical values as complete for the new metrics.
- The business-establishments experiment is a single-variable focused slice, so it is useful as a targeted core-claim check but more statistically fragile than the multi-variable compact core experiment.
