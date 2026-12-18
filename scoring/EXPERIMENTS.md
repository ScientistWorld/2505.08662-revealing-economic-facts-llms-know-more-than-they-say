# Experiment Overview

Both experiments score the same artifact on the same held-out counties: every
county of 20 US states whose statistics are withheld (1,559 counties). The
labels, state assignment, transforms and the direct-answer baseline all come
from `eval/test/`. The visible slice (`scores_train.json`) applies identical
metrics to the 31 visible states.

## county_statistics_core (weight 0.7)

Can a system turn one fixed language model into usable estimates of nine
county statistics for places whose statistics it never saw? The nine range from
widely reported (population, incomes, home values) to rarely quoted (business
establishments per 100,000 people, commute time, homeownership). Each statistic
is scored on:

- ranking counties across the held-out states;
- ranking counties within each held-out state, so that knowing only which
  states are richer or larger is not enough;
- calibration relative to the best constant guess.

Each score is averaged over the nine. The experiment also reports how far the
system improves on the same model's direct numeric answers.

## county_business_establishments (weight 0.3)

The same measurement for the one statistic where the model's direct answers
carry no usable signal (rank correlation below zero on held-out states). It
tests whether knowledge the model cannot state can still be turned into
estimates: the paper's central claim, for the case it says matters most.

## Paper context

`scoring/reference.json` keeps the paper's reported US-county numbers under
`_paper_lme` / `_paper_text_output`. They come from different data sources,
statistics and cross-validation design, so they are context, not targets.
