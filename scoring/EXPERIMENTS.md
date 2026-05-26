# Experiment Overview

## county_statistics_core

Paper-scale reference experiment from Table AIII. It is retained in
`scoring/reference.json` for context, but the runnable compact reproduction
uses `compact_county_statistics_core`.

## compact_county_statistics_core

Tests whether a county-statistics estimation system can produce useful numeric
rankings for held-out geographic groups. The experiment compares estimates with
observed county statistics and also checks whether the estimates improve on the
same model's direct numeric text answers. The current runnable benchmark is a
compact public-data version used to verify the reproduction pipeline; the paper
reference numbers document the full US-county target.

## county_business_establishments

Paper-scale reference experiment from Table AIII. It is retained in
`scoring/reference.json` for context, but the runnable compact reproduction
uses `compact_county_business_establishments`.

## compact_county_business_establishments

Tests one county-level statistic from the paper's US-county table: business
establishments per 100,000 people. The purpose is to provide a focused minimum
core-claim setting where the model must rank held-out counties and also beat
direct numeric text answers from the same prompt family.

## Score Artifacts

- `scores.json`: focused core-claim run used for the standard automated
  comparison.
- `scores_core_claim.json`: copy of the focused core-claim result.
- `scores_multivar_7b.json`: broader six-variable diagnostic run. It extends
  the positive effect to one additional variable, but its six-variable mean does
  not beat direct text output.
