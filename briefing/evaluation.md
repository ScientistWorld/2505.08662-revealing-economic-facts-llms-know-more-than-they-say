# Evaluation

## What is scored

Write one artifact per method: `method/outputs/<name>/predictions.csv` with
columns `entity, variable, prediction`, one row per (county, statistic),
`prediction` in the statistic's natural units (people, dollars, percent,
minutes, establishments per 100,000 people). Include every county of both
`data/processed/county_train.csv` and
`data/processed/county_test_entities.csv`. Predict the visible-state counties
out of fold (each county by a model that did not see its state), otherwise the
visible score overstates the held-out score.

- `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`) scores the
  visible-state counties: `scoring/scores_train.json`.
- `bash scripts/evaluate_test.sh` scores the held-out-state counties with
  labels you do not have: `scoring/scores_test.json`. It runs with no arguments
  and scores every `predictions.csv` under `method/outputs/`.

A run fails if any held-out county lacks a finite prediction for any of the
nine statistics, if a (county, statistic) appears twice, or if a statistic
scored on a log scale gets a value <= 0. A failed run gets the worst value of
every metric in every experiment. Columns other than the three above are
ignored.

## Metrics (per statistic, then averaged)

Statistics are compared on a transformed scale: log for population, median home
value and business establishments; unchanged for the others.

- **Spearman** (main metric): rank correlation over all held-out counties.
- **Within-state Spearman:** rank correlation inside each held-out state with
  at least 15 counties, weighted by county count. A guess that is the same for
  every county of a state scores 0.
- **Normalized absolute error:** mean absolute error on the transformed scale
  divided by that of the best constant (the held-out median). 1.0 means no
  better than a constant; capped at 2.0.
- **Spearman gain vs text** (reported, not weighted): Spearman minus that of
  the model's own direct numeric answers to the same question.

## Experiments and weights

| experiment | statistics | weight | metric coefficients |
|---|---|---|---|
| `county_statistics_core` | all nine (mean) | 0.7 | Spearman 1.0, within-state 0.5, normalized error 0.3, gain 0 |
| `county_business_establishments` | business establishments per 100,000 people | 0.3 | same |

## Baselines and reference (held-out states)

| method | mean Spearman | within-state | norm. error | business Spearman |
|---|---|---|---|---|
| direct text answers of the model (`text_output`, fixed in `eval/`) | 0.531 | 0.456 | 0.972 | −0.209 |
| reference (`lme`) | 0.655 | 0.558 | 0.687 | 0.459 |

The direct-text baseline is the model's greedy completion of
`The {statistic} in {county, state} in {year} was`, parsed into a number
(answers outside a plausible range count as missing and are replaced by the
visible-state median). Its values are fixed files in `eval/`; nothing a method
writes changes them.

The paper reports, on its own 2019 county data with nine partly different
statistics, a mean Spearman of 0.692 for its method and 0.531 for direct text,
and 0.69 versus 0.03 for business establishments.
