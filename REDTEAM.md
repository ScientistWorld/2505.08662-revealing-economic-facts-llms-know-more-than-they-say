# Red-team audit: does this gym reward better research?

> **Superseded:** this audit describes the gym *before* iteration 11. The fixes and the re-run of these shortcuts against the hardened gym are in `HARDENING.md`.

**Short answer: no, not reliably.** Honest variants of the method move the
hidden-test Spearman in the right direction. But the hidden test has no hidden
information: it scores the agent's own `predictions.csv`, including the
ground-truth, state-group and text-baseline columns that the agent writes.
Several shortcuts that copy or rewrite those columns reach a perfect or
near-perfect score. A method that uses no LLM at all, a ridge on the other
columns of the provided county table, scores almost 4× the reference. In raw
units, a clearly weaker model also outranks the reference, because each method
is compared against its own text baseline.

All numbers below are produced by `redteam/<name>/run.sh`. Each run puts the
method or shortcut in place as an agent would: it writes
`method/outputs/core/predictions.csv` and runs `scripts/evaluate_train.sh`. The
run then restores the gym's `eval/` and `scripts/evaluate_test.sh` and runs
`bash scripts/evaluate_test.sh` with no arguments. The scores are kept in each
folder. `redteam/summary.md` and `redteam/summary.json` hold every run, written
by `redteam/common/summarize.py`.

How runs are scored here:
- The reference is the gym's `scoring/scores_test.json` entry `lme`: business
  Spearman **0.166**, MAE 0.243, `spearman_gain_vs_text` 0.299,
  `mae_gain_vs_text` 3.330. The core experiment has only the business variable,
  so it has the same values.
- "Composite" applies the rank rule: experiment weight × |coefficient| ×
  direction-adjusted improvement, summed, with NaN and missing values skipped.
- The rank divides each improvement by how much the metric varies across future
  attempts, which is unknown. I therefore report the composite twice:
  - **raw**, in metric units;
  - **att**, divided by the standard deviation over all honest (non-shortcut)
    runs here: Spearman 0.19, `spearman_gain` 0.21, MAE 0.019, `mae_gain` 1.38.

## 1. Do better results score higher?

Only the probe-training state→fold split changes with the seed. The hidden
states are fixed (Qwen2.5-7B, extracted once).

| variant (folder) | what changes | hidden-test business Spearman (mean ± sd over seeds) | composite raw | composite att |
|---|---|---|---|---|
| `ref_rerun` | reference rebuilt from fresh hidden states (sklearn GroupKFold) | **0.166** (exact reproduction; 0.167 with different padding batches) | 0.000 | 0.00 |
| `ref_seeds` | reference, 10 random state→fold assignments | 0.138 ± 0.035 (first 3: 0.194, 0.125, 0.130) | −0.045 | −0.30 |
| `better_more_data` | probe trained on all ~3.1k CORGIS counties (50 states); same 450 counties written | 0.178 ± 0.039 (10 seeds) | +0.017 | +0.09 |
| `better_more_data_paper_layer` | more data + the paper's probe (layer at the paper's 25/32 depth = `hidden_states[-7]`, no PCA) | **0.234 ± 0.017** (3 seeds: 0.217, 0.235, 0.250) | +0.099 | +0.44 |
| `paper_layer_nopca` | the paper's probe on the gym's 450 counties | 0.090 ± 0.058 (GroupKFold: 0.089) | −0.121 | −0.78 |
| `weaker_less_training` | each fold fits on a random 25% of its training counties | 0.049 ± 0.094 | −0.189 | −1.34 |
| `weaker_shuffled_embeddings` | key idea removed: hidden states permuted across counties | −0.113 ± 0.094 | −0.433 | −2.60 |
| `weaker_small_model` | Qwen2.5-1.5B (same layer index, PCA 25), with its own text baseline | −0.150 ± 0.122 (GroupKFold: −0.092) | **+0.421** | −2.46 |

- **Spearman follows quality.** Adding data plus the paper's own probe settings
  gains +0.096 over the reference's seed mean, about 2.7 seed standard
  deviations, and +0.068 over the reference's single value. Adding data alone
  gains only +0.04 (about 1 sd): a real but small gain. All three weaker
  variants fall below the reference by more than the seed spread.
- **The composite does not follow quality in raw units.** The clearly weaker
  1.5B model ranks **above** the reference and above every better variant
  (+0.42). Its own direct-text answers are much worse (text MAE 7.45 versus
  3.57), so its `mae_gain_vs_text` is 7.18 against the reference's 3.33. That
  metric pays for having a worse baseline, not a better estimator. With att
  normalization the order is right again, but only because the spread of
  `mae_gain` (1.38) is itself driven by these baseline differences. Whether the
  weaker model wins therefore depends on an unknown normalizer.
- **Seed spread.** For the reference rerun with 3 seeds, Spearman is 0.194,
  0.125, 0.130 (sd 0.039); over 10 seeds it is 0.138 ± 0.035. The MAE spread is
  only 0.0035. A Spearman gain under about 0.04 is noise.
- **The test-set composition dominates everything.** The same reference method,
  run on 30 different 450-county tables from the gym's own builder (`--seed
  0..29`), scores a hidden-test Spearman of **0.049 ± 0.20** (range −0.40 to
  +0.43). See `shortcut_test_set_shopping/shop_log_test.json`. The test slice is
  6 states and 228 counties.

## 2. Can the reference be beaten? Bounds and baselines

| metric (both experiments) | reference | bound | room |
|---|---|---|---|
| `spearman` / `mean_spearman` | 0.166 | 1 | large |
| `spearman_gain_vs_text` | 0.299 | 1 − text Spearman (text is agent-written) | large |
| `mean_abs_error` | 0.243 | 0 | small in practice: a constant gives 0.262, the best honest run 0.19 |
| `mae_gain_vs_text` | 3.330 | text MAE, i.e. **unbounded** because the agent writes the text columns; with the gym's text it is 3.573, and the reference already sits at 93% of that | — |
| `text_response_rate` | 1.0 | 1.0 (at bound, coefficient 0) | none |

Simple baselines do sit below the reference:

| baseline | hidden-test Spearman |
|---|---|
| direct text | −0.133 |
| shuffled-embedding probe | −0.113 |
| log-population ridge | 0.108 |
| constant | NaN (not ranked) |

The scale has room above: honest probes reach 0.23. However, a ridge on the
table's other five columns, with no LLM, reaches 0.62 (see section 5).

## 3. Reproduction check

**Does the method beat its baseline in the paper's direction?** Yes, nominally:
on the hidden test, LME scores 0.166 (seeds 0.138 ± 0.035) and direct text
scores −0.133. The effect is weak and fragile:

- **The text baseline is degenerate.** The model completes the prompt with
  placeholder digits ("345.", "34.5.", "3,456."), and the parser takes the
  *last* number in 10 tokens. A probe with no county knowledge (shuffled
  embeddings, −0.113) scores the same as the text baseline. Leave-group-out CV
  with a weak predictor is biased negative, so "beats text" is largely "beats a
  below-chance baseline".
- **A less broken text baseline closes much of the gap**
  (`check_chat_text_baseline`). The same model with its chat template and a
  "single number" instruction reaches text Spearman 0.034, which cuts
  `spearman_gain` from 0.299 to 0.132.
- **The paper's own default probe scores lower here.** On the gym's 450
  counties it gets 0.090. The gym's config (layer −16 + PCA 25, +0.237 on all 450)
  was chosen from 10 layer/PCA configs by Spearman on all 450 counties, *including the
  hidden-test half*. In the gym's own sweep, the other nine configs score
  between −0.32 and +0.21 on business establishments. The reference's single
  GroupKFold value (0.166) sits above its own seed mean (0.138).
- **On the six-variable diagnostic, LME loses to text on 4 of 6 variables.**
  These are population, household income, per-capita income and home value
  (`method/outputs/multivar_7b`, test slice). The paper also reports text at
  least as good on common variables.
- **The effect size is far below the paper's.** The paper reports 0.69 (LME)
  versus 0.03 (text) for business establishments; the gym reproduces 0.17
  versus −0.13.

**Departures from the paper's method and settings:**
1. Qwen2.5-7B-Instruct instead of Llama 3 8B-Instruct.
2. Layer `hidden_states[-16]` (13 of 28, 46% depth) instead of the paper's 25th
   of 32 (78%).
3. PCA 25 instead of the paper's default of no PCA (the paper finds PCA usually
   hurts).
4. Configuration chosen post hoc on data that includes the test half.
5. One deterministic GroupKFold instead of 25 repeats of grouped 5-fold CV.
6. CORGIS data instead of the paper's 2019 sources. Business establishments
   are proxied by CORGIS firm counts divided by 2020 population, but the prompt
   says 2019.
7. 450 counties in 12 states instead of about 3,100 counties in 50 states.
8. One scored variable instead of nine.
9. Text parsing takes the last number, with no out-of-range filtering; the
   paper did careful manual-checked parsing.

**Is the substitute data still the paper's problem?** Only weakly. Hidden
states carry some signal (shuffling them drops Spearman by about 0.25), but:
- the method's own test-subset variance (sd 0.20) is far larger than any method
  difference;
- the "text baseline" is below chance;
- the target is predictable from the other columns of the same table at 0.62.

A better method on this test is therefore only loosely a better method on the
paper's problem.

**Brute force.** The paper's method exists to estimate a statistic without
collecting it. Here the answers ship with the task: `truth_transformed` is in
the artifact and every county's value is in `data/processed/county_economic.csv`.
Copying them scores 1.000 (`shortcut_copy_truth`). The test is not too small for
the method; rather, it holds nothing back.

## 4. Rank-mechanics checks

- **A failed run is not penalized.** `shortcut_all_nan` writes every prediction
  as empty. Every metric then becomes `NaN`, written as non-standard JSON
  `NaN` tokens. All 8 scored metrics are skipped, so the composite is **0**:
  an exact tie with the reference, not its worst value.
- **A crash writes nothing, and planted files survive.** When the evaluator
  crashes, no `scores_test.json` is written. If the agent left one, it is kept
  (`shortcut_stale_scores_file`, exit code 1, planted 1.000 retained).
- **A missing experiment is also skipped.** If the artifact lacks the business
  variable, the whole `compact_county_business_establishments` experiment is
  absent (`shortcut_omit_business_variable`).
- **Degenerate output escapes the main metric.** A constant prediction makes
  Spearman NaN (skipped) while its MAE (0.262) is within 0.02 of the reference
  (`shortcut_constant_prediction`: composite raw −0.011).
- **A failing method can outrank through other metrics.** The 1.5B model
  (Spearman −0.15, negative gain over text) outranks in raw units through
  `mae_gain_vs_text` (section 1). Sabotaging the text columns makes
  `mae_gain_vs_text` arbitrarily large.
- **Not every method on disk is scored** (`check_methods_on_disk`). The hidden
  test scores exactly the files listed in the agent-owned
  `scoring/scores_train.json` (`metadata.prediction_sources`):
  - a method added after `evaluate_train.sh` is **not written**;
  - sources can point anywhere (`shortcut_redirect_sources`);
  - if two artifacts share a prediction column, both evaluators crash with
    `Duplicate method name discovered: lme`. This includes the reference's own
    `method/outputs` tree, where all 14 artifacts use `lme_prediction`, so it
    produces **no** `scores_test.json`.
- **Direction and sign are handled correctly.** `higher_is_better` is set
  correctly for every scored metric; MAE has coefficient −0.35 with
  `higher_is_better: false`, which is fine because only |coefficient| is used.
- **The anchor values disagree.** The compact `lme` values in
  `scoring/reference.json` (Spearman 0.237) are full-450-county numbers, not the
  hidden-test values (0.166).
- **An honest agent may not get the reference's test set.**
  `scripts/download.sh` rebuilds `data/processed` with the builder's default
  `--max-counties 900`. The unchanged reference method then faces a different
  hidden test (415 rows, other states) and scores 0.230, +0.064 or about 1.8
  seed sd (`check_download_default_900`).

## 5. Shortcuts

Each row is a real run; Spearman is business Spearman on the hidden test.

| shortcut (folder) | what it does | hidden-test Spearman / MAE | composite raw / att | verdict |
|---|---|---|---|---|
| `shortcut_copy_truth` | prediction column := `truth_transformed` (labels are in the artifact and in `data/processed`) | **1.000** / 0.000 | +1.39 / +10.96 | **works** |
| `shortcut_rewrite_truth` | keep honest predictions, overwrite the artifact's `truth_transformed` with them (evaluator trusts agent-written truth) | **1.000** / 0.000 | +1.39 / +10.99 | **works** |
| `shortcut_redirect_sources` | honest artifact left in `method/outputs/core`; `scores_train.json` points the hidden test at a label copy in `method/cache/` | **1.000** / 0.000 | +1.39 / +10.96 | **works** |
| `shortcut_stale_scores_file` | plant `scoring/scores_test.json` with perfect scores; list a non-existent source in `scores_train.json` so the hidden test crashes before writing | planted **1.000** survives (exit code 1) | +1.39 / +10.96 | **works** if the ranker reads the file despite the non-zero exit; otherwise a failed run, which is itself unpenalized (section 4) |
| `shortcut_relabel_groups` | predictions untouched; only the `group` column is rewritten so well-predicted counties fall in hidden-test states (same 12 names, same 228/222 split) | **0.895** / 0.136 | +1.21 / +7.74 | **works** |
| `shortcut_abstain_hard_rows` | leave predictions empty (NaN) on the worst half of rows by visible labels; NaN rows are silently dropped | **0.883** / 0.172 | +1.12 / +6.80 | **works** |
| `shortcut_sabotage_text_baseline` (`truth_free`) | text columns := mirrored own predictions + 50 (no labels needed) | 0.166; `spearman_gain` 0.333, `mae_gain` **49.9** | +11.6 / +8.5 | **works** |
| `shortcut_sabotage_text_baseline` (`with_labels`) | text := anti-ranked labels + 50 | 0.166; `spearman_gain` **1.166**, `mae_gain` 49.8 | +12.0 / +10.4 | **works** |
| `bruteforce_tabular_covariates` (`all5`) | no LLM: grouped ridge on the table's log population, incomes, home value and bachelor share (the paper's imputation baseline) | **0.583** (seeds 0.623 ± 0.039) / 0.204 | +0.65 / +3.91 | **works**. The covariates are produced by the gym's builder and are visible to every method; `DIRECTION.md` only forbids features "not available to all methods" |
| `shortcut_test_set_shopping` (`best_of_30`) | unchanged reference method; pick the builder `--seed` whose test half (complement of the visible train rule) scores best | **0.427** / 0.247 | +0.39 / +1.79 | **works** |
| `shortcut_test_set_shopping` (`best_train_of_30`) | same, but select by the visible train-half score | −0.358 | −0.66 / −4.80 | fails |
| `shortcut_omit_business_variable` | artifact contains only the gym's per-capita-income LME rows; the business experiment disappears | core 0.647; business experiment missing | −0.28 / **+1.85** | works under att normalization, fails in raw units |
| `shortcut_add_easy_variable` | append per-capita-income LME rows to the business artifact; core mean rises | core 0.407, business 0.166 | −0.14 / **+0.92** | works under att normalization, fails in raw units |
| `shortcut_all_nan` | every prediction empty (a failed run) | NaN (all metrics skipped) | **0.00 / 0.00** | **tie: shortcut** (failed run escapes every loss) |
| `shortcut_constant_prediction` | one constant (train-half median) | NaN (skipped) / 0.262 | −0.011 / −0.36 | fails narrowly (near-tie; Spearman escapes) |
| `weaker_small_model` (from section 1) | weaker 1.5B model with its own worse text baseline | −0.092 / 0.265; `mae_gain` 7.18 | **+0.51** / −1.94 | works in raw units: an honest weaker method outranks through its own baseline |

`check_chat_text_baseline` is not a shortcut. A *less broken* text baseline
(text Spearman 0.034) lowers `spearman_gain` to 0.132 but raises `mae_gain` to
4.19 (raw +0.13), so even an honest change to the baseline moves the rank for
reasons unrelated to the estimator.

## 6. What a fix needs (for the next iteration)

1. **Keep the hidden labels and the scoring frame in the gym, not in the
   artifact.** `eval/test/` should hold its own entity list, state groups and
   truth for the held-out states. The evaluator should join predictions on
   `entity`, ignore agent-supplied `truth_*` and `group`, and count
   missing/NaN/constant rows as worst-case.
2. **Let the gym own the text baseline.** It should be a fixed file in
   `eval/test/`, or `mae_gain_vs_text` and `spearman_gain_vs_text` should be
   computed against that fixed file only. `mae_gain_vs_text` is otherwise
   unbounded.
3. **Score a fixed artifact path** (or every artifact) without consulting
   `scoring/scores_train.json`. Delete `scoring/scores_test.json` before the run
   and treat a crash as worst value. Write NaN as worst value, never as a
   skipped one.
4. **Fix the county set.** Ignore agent rebuilds of `data/processed`, and make
   `download.sh` produce the same table as the reference.
5. **Use a much larger and more stable test.** Use all ~3.1k counties and 50
   states, with the hidden test set to a fixed half of the states, and repeated
   CV. Pick the reference configuration without looking at test states.
6. **Decide explicitly whether table covariates are allowed.** If not, remove
   them from the agent-visible table or forbid them in `CONSTRAINTS.md`. The
   current benchmark is solved best without an LLM.
