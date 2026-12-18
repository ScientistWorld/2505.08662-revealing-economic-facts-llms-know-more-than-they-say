# Evaluation Targets

All numbers are on the held-out states (`scripts/evaluate_test.sh`, written to
`scoring/scores_test.json`). The reference is the gym's run of the paper's
method (`lme`); `text_output` is the model's own direct answers.

## Primary: county_statistics_core.mean_spearman

Rank correlation over held-out counties, averaged over nine statistics.

| | value |
|---|---|
| direct text answers | 0.531 |
| reference | 0.655 |
| paper (own data, context only) | 0.692 LME, 0.531 text |

## Primary: county_business_establishments.spearman

| | value |
|---|---|
| direct text answers | −0.209 |
| reference | 0.459 |
| paper (context only) | 0.69 LME, 0.03 text |

## Constraint: county-level knowledge, not state-level guesses

`mean_within_state_spearman` / `within_state_spearman` (coefficient 0.5):
rank correlation inside each held-out state. A rule that gives every county of
a state the same value scores 0, so knowledge of the states alone does not pay.
Reference: 0.558 (core), 0.332 (business). Direct text: 0.456, −0.132.

## Constraint: calibrated values

`mean_normalized_abs_error` / `normalized_abs_error` (coefficient 0.3, lower
is better): absolute error relative to the best constant. Reference: 0.687
(core), 0.876 (business). Direct text: 0.972, 2.0 (capped).

## Constraint: beats what the model says

`mean_spearman_gain_vs_text` / `spearman_gain_vs_text` (reported, coefficient
0 because it moves one-for-one with Spearman against the fixed baseline):
reference +0.124 (core), +0.668 (business). The paper's claim needs this gain
to be positive.

## Constraint: a complete, valid answer

Every held-out county needs a finite, possible prediction for every statistic.
Otherwise the run fails and takes the worst value everywhere (Spearman −1,
normalized error 2.0).
