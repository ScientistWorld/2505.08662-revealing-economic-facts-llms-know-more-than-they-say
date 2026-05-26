# Evaluation Targets

## Paper Reference: county_statistics_core

Documents the paper-scale Table AIII target in `scoring/reference.json`. The
runnable public-data substitute below uses distinct `compact_*` score keys so
validation does not compare substitute numbers directly to paper-scale numbers.

## Primary: compact_county_statistics_core

Tests whether numeric estimates for county-level statistics rank held-out
counties similarly to observed values under grouped-by-state evaluation.

- **Metric**: `mean_spearman` across evaluated variables, higher is better.
- **Evaluation**: run `bash scripts/evaluate.sh <predictions.csv>` after a
  method writes prediction artifacts in the expected format.

## Constraint: improvement_over_text_output

Tests whether the system improves on direct numeric answers from the same
prompted language model, rather than merely solving an easier supervised
prediction task.

- **Metrics**: `spearman_gain_vs_text` and `mae_gain_vs_text`, higher is
  better.
- **Evaluation**: `scripts/evaluate.sh` computes the gain from the same
  prediction artifact used for the primary metric.

## Constraint: calibrated_transformed_values

Checks that a method does not only improve rank order while producing
badly-scaled transformed values.

- **Metric**: `mean_abs_error`, lower is better.
- **Evaluation**: `scripts/evaluate.sh` computes absolute error on the
  transformed scale from saved prediction artifacts.

## Paper Reference: county_business_establishments

Documents the paper-scale business-establishments row in
`scoring/reference.json`.

## Primary: compact_county_business_establishments

Tests a paper-reported county variable where direct text answers are weak:
business establishments per 100,000 people. This is the focused minimum setting
for assessing the core claim on the compact public-data benchmark.

- **Metric**: `spearman`, higher is better.
- **Evaluation**: run `bash scripts/evaluate.sh <predictions.csv>` after a
  method writes prediction artifacts that include
  `business_establishments_per_100k`.

## Constraint: parseable_text_baseline

Tracks whether the direct-answer baseline produced enough parseable numeric
outputs for a meaningful comparison.

- **Metric**: `text_response_rate`, higher is better.
- **Evaluation**: `scripts/evaluate.sh` reports the parseable fraction from the
  method artifact.
